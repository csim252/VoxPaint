#include <juce_audio_utils/juce_audio_utils.h>
struct Block { double a, b; int f; };
static const char* names[] = { "TAPE", "PHONE", "REVERSE", "THROW", "STUTTER", "DEMON", "DOUBLER", "HARMONY", "AUTOTUNE" };
static const juce::uint32 cols[] = { 0xffffe04a, 0xffff9d3b, 0xff4f8cff, 0xffb56cff, 0xff3dff8b, 0xff8b7bff, 0xff2fd39b, 0xff7fe0e0, 0xffffffff };
static const int order[] = { 8, 3, 2, 4, 0, 5, 6, 1, 7 };

// aligned overlap-add pitch shifter (keeps length)
static std::vector<float> shift(const std::vector<float>& x, double ratio, double sr) {
    const int n = (int) x.size(), N = (int) (sr * 0.04) & ~1, H = N / 2, R = (int) (sr * 0.012), L = (int) (n * ratio) + N + 2;
    std::vector<float> z((size_t) L, 0.0f), y((size_t) n, 0.0f);
    auto at = [&](int i) { return i >= 0 && i < n ? x[(size_t) i] : 0.0f; };
    int prev = 0; bool first = true;
    for (int g = -H; g < n * ratio; g += H) {
        int a = (int) (juce::jmax(0, g + H) / ratio) - H;
        if (!first) {
            const int want = prev + H; float best = -1e9f; int bd = 0;
            for (int d = -R; d <= R; d += 2) {
                float xy = 0, yy = 1e-9f;
                for (int i = 0; i < N; i += 4) { const float v = at(a + d + i); xy += v * at(want + i); yy += v * v; }
                const float q = xy / std::sqrt(yy); if (q > best) { best = q; bd = d; }
            }
            a += bd;
        }
        prev = a; first = false;
        for (int i = 0; i < N; ++i) if (g + i >= 0 && g + i < L)
            z[(size_t) (g + i)] += (0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * i / N)) * at(a + i);
    }
    for (int i = 0; i < n; ++i) { const double q = i * ratio; const int k = (int) q; const float f = (float) (q - k); y[(size_t) i] = z[(size_t) k] * (1 - f) + z[(size_t) k + 1] * f; }
    return y;
}

// autotune: detect the period, then PSOLA each grain to the nearest semitone (keeps formants)
static std::vector<float> tune(const std::vector<float>& x, double sr) {
    const int n = (int) x.size(), lo = (int) (sr / 600), hi = (int) (sr / 70), W = (int) (sr * 0.025), hop = (int) (sr * 0.01);
    std::vector<int> per;
    for (int s = 0; s < n; s += hop) {
        std::vector<float> d((size_t) hi + 1, 1.0f); float run = 0; int best = 0;
        for (int l = 1; l <= hi && s + W + hi < n; ++l) {
            float e = 0; for (int i = 0; i < W; i += 2) { const float v = x[s + i] - x[s + i + l]; e += v * v; }
            run += e; d[l] = run > 0 ? e * l / run : 1.0f;
        }
        for (int l = lo; l < hi; ++l) if (d[l] < 0.2f) { while (l + 1 < hi && d[l + 1] < d[l]) ++l; best = l; break; }
        per.push_back(best);
    }
    auto periodAt = [&](int i) { return per[(size_t) juce::jmin((int) per.size() - 1, i / hop)]; };
    std::vector<int> mark;
    for (int a = 0; a < n;) {
        mark.push_back(a);
        const int T = periodAt(a); int next = a + (T ? T : (int) (sr * 0.005));
        if (T) { int top = next; for (int i = next - T / 5; i <= next + T / 5 && i < n; ++i) if (top >= n || x[i] > x[top]) top = i; next = top; }
        a = next;
    }
    std::vector<float> y((size_t) n, 0.0f), norm((size_t) n, 0.0f);
    size_t j = 0;
    for (double s = 0; s < n;) {
        while (j + 1 < mark.size() && std::abs(mark[j + 1] - s) <= std::abs(mark[j] - s)) ++j;
        const int m = mark[j]; int T = periodAt(m); double ratio = 1;
        if (T) { const double midi = 69 + 12 * std::log2(sr / T / 440); ratio = std::pow(2.0, (std::round(midi) - midi) / 12); }
        else T = (int) (sr * 0.005);
        for (int i = -T; i < T; ++i) {
            const int o = (int) s + i; if (o < 0 || o >= n || m + i < 0 || m + i >= n) continue;
            const float w = 0.5f + 0.5f * std::cos(3.14159265f * i / T);
            y[o] += w * x[m + i]; norm[o] += w;
        }
        s += T / ratio;
    }
    for (int i = 0; i < n; ++i) y[i] = norm[i] > 0.001f ? y[i] / norm[i] : x[i];
    return y;
}

struct Proc : juce::AudioProcessor {
    juce::AudioBuffer<float> dry, wet;
    juce::SpinLock lock;
    std::atomic<bool> rec { false };
    std::atomic<int> len { 0 }, pos { 0 };
    std::atomic<double> bpm { 140.0 };
    double sr = 0;
    std::vector<Block> blocks, redo;
    std::atomic<bool> preview { false }, loop { false };
    float mix[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    bool load(const juce::File& file) {
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> r(fm.createReaderFor(file));
        if (!r || sr <= 0) return false;
        const double ratio = r->sampleRate / sr;
        const int in = (int) juce::jmin((juce::int64) (r->sampleRate * 240), r->lengthInSamples), out = juce::jmin((int) (in / ratio), dry.getNumSamples());
        juce::AudioBuffer<float> src(2, in + 8), dst(2, out); src.clear();
        r->read(&src, 0, in, 0, true, true);
        for (int c = 0; c < 2; ++c) { juce::LagrangeInterpolator li; li.process(ratio, src.getReadPointer(c), dst.getWritePointer(c), out, in + 8, 0); }
        const juce::SpinLock::ScopedLockType l(lock);
        rec = false; preview = false; blocks.clear(); redo.clear(); dry.clear(); wet.clear();
        for (int c = 0; c < 2; ++c) { dry.copyFrom(c, 0, dst, c, 0, out); wet.copyFrom(c, 0, dst, c, 0, out); }
        len = out; pos = 0; changed = true; return true;
    }

    Proc() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo()).withOutput("Out", juce::AudioChannelSet::stereo())) {}
    juce::MemoryBlock flac;
    std::atomic<bool> changed { true };
    // change sample rate without throwing the audio away
    void allocate(double r) {
        const int old = len; juce::AudioBuffer<float> keep;
        if (old > 0) { keep.makeCopyOf(dry); keep.setSize(2, old + 8, true, true, false); }
        dry.setSize(2, (int) (r * 240)); dry.clear(); int out = 0;
        if (old > 0) {
            const double ratio = sr / r; out = juce::jmin((int) (old / ratio), dry.getNumSamples());
            for (int c = 0; c < 2; ++c) { juce::LagrangeInterpolator li; li.process(ratio, keep.getReadPointer(c), dry.getWritePointer(c), out, old + 8, 0); }
        }
        wet.makeCopyOf(dry); sr = r; len = out; changed = true;
    }
    void prepareToPlay(double r, int) override {
        if (r == sr) return;
        { const juce::SpinLock::ScopedLockType l(lock); allocate(r); }
        render();
    }
    void processBlock(juce::AudioBuffer<float>& io, juce::MidiBuffer&) override {
        auto* head = getPlayHead(); juce::Optional<juce::AudioPlayHead::PositionInfo> p;
        if (head != nullptr) p = head->getPosition();
        if (p) if (auto b = p->getBpm()) bpm = *b;
        if (!p || !p->getIsPlaying()) {
            if (!preview) return;
            juce::SpinLock::ScopedTryLockType l(lock); if (!l.isLocked()) return;
            const int at = pos, m = juce::jmin(io.getNumSamples(), len - at);
            if (m <= 0) { if (!loop) preview = false; pos = 0; return; }
            for (int c = 0; c < io.getNumChannels() && c < 2; ++c) io.copyFrom(c, 0, wet, c, at, m);
            pos = at + m; return;
        }
        preview = false;
        auto t = p->getTimeInSamples(); if (!t) return;
        const auto s = *t; const int n = io.getNumSamples();
        if (s < 0 || s + n > dry.getNumSamples()) return;
        pos = (int) s;
        juce::SpinLock::ScopedTryLockType l(lock); if (!l.isLocked()) return;
        for (int c = 0; c < io.getNumChannels() && c < 2; ++c) {
            if (rec) { dry.copyFrom(c, (int) s, io, c, 0, n); wet.copyFrom(c, (int) s, io, c, 0, n); }
            else if (s + n <= len) io.copyFrom(c, 0, wet, c, (int) s, n);
        }
        if (rec) { len = juce::jmax(len.load(), (int) s + n); changed = true; }
    }
    void render() {
        const int total = len; if (total == 0) return;
        juce::AudioBuffer<float> tmp; tmp.makeCopyOf(dry);
        const int beat = (int) (60.0 / bpm * sr);
        for (auto& blk : blocks)
            for (int c = 0; c < 2; ++c) {
                const int a = (int) (blk.a * total), n = (int) (blk.b * total) - a;
                if (n < 64) continue;
                float* d = tmp.getWritePointer(c);
                std::vector<float> x(d + a, d + a + n), y(x);
                float pk = 0.0001f; for (float v : x) pk = juce::jmax(pk, std::abs(v));
                if (blk.f == 0) for (int i = 0; i < n; ++i) {
                    const double j = i - (double) i * i / (2.0 * n); const int k = (int) j; const float f = (float) (j - k);
                    y[i] = (x[k] * (1 - f) + x[juce::jmin(k + 1, n - 1)] * f) * (float) (1 - std::pow((double) i / n, 6));
                }
                if (blk.f == 1) {
                    const float hp = (float) std::exp(-juce::MathConstants<double>::twoPi * 450 / sr), lp = (float) std::exp(-juce::MathConstants<double>::twoPi * 2900 / sr);
                    float s1 = 0, s2 = 0, s3 = 0, s4 = 0;
                    for (int i = 0; i < n; ++i) {
                        float v = x[i];
                        s1 = (1 - hp) * v + hp * s1; v -= s1; s2 = (1 - hp) * v + hp * s2; v -= s2;
                        s3 = (1 - lp) * v + lp * s3; s4 = (1 - lp) * s3 + lp * s4;
                        y[i] = std::tanh(s4 / pk * 7) * pk * 0.6f;
                    }
                }
                if (blk.f == 2) std::reverse(y.begin(), y.end());
                if (blk.f == 3) {
                    for (int e = 1; e <= 4; ++e) {
                        const float g = mix[3] * 0.75f * std::pow(0.6f, (float) e - 1) * (e % 2 == c ? 0.3f : 1.0f);
                        for (int i = 0; i < n && a + i + beat * e < total; ++i) d[a + i + beat * e] += x[i] * g;
                    }
                    continue;
                }
                if (blk.f == 4) { const int q = juce::jmax(1, beat / 4); for (int i = 0; i < n; ++i) y[i] = x[i % q]; }
                if (blk.f == 5) {
                    const auto lo = shift(x, c ? 0.503 : 0.497, sr), mid = shift(x, c ? 0.67 : 0.665, sr);
                    const float lp = (float) std::exp(-juce::MathConstants<double>::twoPi * 3200 / sr); float st = 0;
                    for (int i = 0; i < n; ++i) { st = (1 - lp) * std::tanh((lo[i] + mid[i] * 0.7f) / pk * 1.8f) + lp * st; y[i] = st * pk; }
                }
                if (blk.f == 6) {
                    const auto v = shift(x, c ? 1.008 : 0.992, sr); const int del = (int) (sr * (c ? 0.024 : 0.015));
                    for (int i = 0; i < n; ++i) y[i] = x[i] * 0.75f + (i >= del ? v[i - del] * 0.75f : 0.0f);
                }
                if (blk.f == 7) {
                    const auto third = shift(x, 1.26, sr), fifth = shift(x, 1.498, sr);
                    for (int i = 0; i < n; ++i) y[i] = x[i] * 0.7f + third[i] * 0.45f + fifth[i] * 0.4f;
                }
                if (blk.f == 8) y = tune(x, sr);
                for (int i = 0; i < n; ++i) { const float w = mix[blk.f] * juce::jmin(1.0f, i / 480.0f, (n - i) / 480.0f); d[a + i] = x[i] * (1 - w) + y[i] * w; }
            }
        for (int c = 0; c < 2; ++c) { float* d = tmp.getWritePointer(c); for (int i = 0; i < total; ++i) { const float m = std::abs(d[i]); if (m > 0.9f) d[i] = std::copysign(0.9f + 0.09f * std::tanh((m - 0.9f) / 0.09f), d[i]); } }
        const juce::SpinLock::ScopedLockType l(lock);
        wet.makeCopyOf(tmp, true);
    }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "LilBrush"; }
    void releaseResources() override {}
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    // everything is stored inside the FL project (audio as lossless FLAC)
    void getStateInformation(juce::MemoryBlock& dest) override {
        const int total = len;
        juce::MemoryOutputStream o(dest, false);
        o.writeInt(0x4c694272); o.writeDouble(sr); o.writeDouble(bpm);
        for (float m : mix) o.writeFloat(m);
        o.writeInt((int) blocks.size());
        for (auto& b : blocks) { o.writeDouble(b.a); o.writeDouble(b.b); o.writeInt(b.f); }
        if (changed.exchange(false)) {
            flac.reset();
            if (total > 0) {
                juce::FlacAudioFormat f;
                auto* stream = new juce::MemoryOutputStream(flac, false);
                std::unique_ptr<juce::AudioFormatWriter> w(f.createWriterFor(stream, sr, 2, 24, {}, 5));
                if (w) w->writeFromAudioSampleBuffer(dry, 0, total); else delete stream;
            }
        }
        o.write(flac.getData(), flac.getSize());
    }
    void setStateInformation(const void* data, int size) override {
        juce::MemoryInputStream in(data, (size_t) size, false);
        if (size < 24 || in.readInt() != 0x4c694272) return;
        const double rate = in.readDouble(); bpm = in.readDouble();
        for (float& m : mix) m = in.readFloat();
        std::vector<Block> loaded;
        for (int i = in.readInt(); --i >= 0 && !in.isExhausted();) {
            Block b; b.a = in.readDouble(); b.b = in.readDouble(); b.f = in.readInt();
            if (b.f >= 0 && b.f < 9) loaded.push_back(b);
        }
        const int at = (int) in.getPosition(), rest = size - at;
        if (rate <= 0 || rest <= 0) return;
        juce::FlacAudioFormat f;
        std::unique_ptr<juce::AudioFormatReader> r(f.createReaderFor(new juce::MemoryInputStream(static_cast<const char*>(data) + at, (size_t) rest, false), true));
        if (!r) return;
        {
            const juce::SpinLock::ScopedLockType l(lock);
            const double device = sr > 0 ? sr : rate;
            dry.setSize(2, (int) (rate * 240)); dry.clear();
            const int n = (int) juce::jmin(r->lengthInSamples, (juce::int64) dry.getNumSamples());
            r->read(&dry, 0, n, 0, true, true);
            sr = rate; len = n; pos = 0; wet.makeCopyOf(dry);
            if (device != rate) allocate(device);
            changed = true;
        }
        blocks = loaded; redo.clear();
        render();
    }
};

struct Editor : juce::AudioProcessorEditor, juce::Timer, juce::FileDragAndDropTarget {
    Proc& p;
    juce::TextButton loadB { "LOAD AUDIO" }, playB { "PLAY" }, recB { "REC" }, undoB { "UNDO" }, redoB { "REDO" }, clearB { "CLEAR" }, drawB { "DRAW" }, eraseB { "ERASE" }, loopB { "LOOP" }, handB { "HAND" }, followB { "FOLLOW" }, snapB { "SNAP" };
    int edit = -1, side = 0; float hover = -1;
    bool panning = false, seeking = false; double panFrom = 0; int lastPos = 0;
    juce::Slider knob[9];
    std::unique_ptr<juce::FileChooser> chooser;
    int cur = 0; double v0 = 0, v1 = 1, start = -1, end = -1;
    Editor(Proc& o) : AudioProcessorEditor(o), p(o) {
        for (auto* b : { &loadB, &playB, &recB, &undoB, &redoB, &clearB, &drawB, &eraseB, &loopB, &handB, &followB, &snapB }) {
            addAndMakeVisible(b); b->setColour(juce::TextButton::buttonColourId, juce::Colour(0xff1e1e20));
        }
        recB.setClickingTogglesState(true); recB.setToggleState(p.rec, juce::dontSendNotification);
        recB.setColour(juce::TextButton::buttonOnColourId, juce::Colours::red);
        recB.onClick = [this] { p.rec = recB.getToggleState(); if (!p.rec) p.render(); };
        for (auto* b : { &drawB, &eraseB, &handB }) { b->setRadioGroupId(2); b->setClickingTogglesState(true); b->setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff5546c8)); }
        drawB.setToggleState(true, juce::dontSendNotification);
        loopB.setClickingTogglesState(true); loopB.setToggleState(p.loop, juce::dontSendNotification);
        loopB.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff5546c8));
        loopB.onClick = [this] { p.loop = loopB.getToggleState(); };
        followB.setClickingTogglesState(true); followB.setToggleState(true, juce::dontSendNotification);
        followB.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff5546c8));
        snapB.setClickingTogglesState(true); snapB.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff5546c8));
        loadB.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser>("Load audio", juce::File(), "*.wav;*.mp3;*.flac;*.ogg;*.aif");
            chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this](const juce::FileChooser& c) { if (c.getResult().existsAsFile()) open(c.getResult()); });
        };
        playB.onClick = [this] { p.preview = !p.preview; };
        undoB.onClick = [this] { if (!p.blocks.empty()) { p.redo.push_back(p.blocks.back()); p.blocks.pop_back(); p.render(); } };
        redoB.onClick = [this] { if (!p.redo.empty()) { p.blocks.push_back(p.redo.back()); p.redo.pop_back(); p.render(); } };
        clearB.onClick = [this] { p.blocks.clear(); p.redo.clear(); p.render(); };
        for (int i = 0; i < 9; ++i) {
            auto& k = knob[i]; addAndMakeVisible(k);
            k.setSliderStyle(juce::Slider::LinearHorizontal); k.setDoubleClickReturnValue(true, 1.0); k.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
            k.setRange(0, 1); k.setValue(p.mix[i], juce::dontSendNotification);
            k.setColour(juce::Slider::trackColourId, juce::Colour(cols[i]));
            k.setColour(juce::Slider::thumbColourId, juce::Colours::white);
            k.onDragEnd = [this, i] { p.mix[i] = (float) knob[i].getValue(); p.render(); };
            k.onValueChange = [this, i] { if (!knob[i].isMouseButtonDown()) { p.mix[i] = (float) knob[i].getValue(); p.render(); } };
        }
        // never keep the keyboard, so Space stays with FL Studio
        setWantsKeyboardFocus(false); setMouseClickGrabsKeyboardFocus(false);
        for (auto* c : getChildren()) { c->setWantsKeyboardFocus(false); c->setMouseClickGrabsKeyboardFocus(false); }
        setResizable(true, true); setResizeLimits(1100, 540, 2200, 1200); setSize(1100, 660); startTimerHz(30);
    }
    void open(const juce::File& f) { if (p.load(f)) { v0 = 0; v1 = 1; recB.setToggleState(false, juce::dontSendNotification); } }
    bool isInterestedInFileDrag(const juce::StringArray&) override { return true; }
    void filesDropped(const juce::StringArray& f, int, int) override { open(juce::File(f[0])); }
    juce::Rectangle<int> wave() const { return { 12, 60, getWidth() - 24, getHeight() - 240 }; }
    juce::Rectangle<int> mini() const { return { 12, getHeight() - 172, getWidth() - 24, 34 }; }
    juce::Rectangle<int> card(int i) const { const int w = (getWidth() - 24) / 9; int slot = 0; while (order[slot] != i) ++slot; return { 12 + slot * w, getHeight() - 126, w - 8, 112 }; }
    double toSong(float x) const { return juce::jlimit(0.0, 1.0, v0 + (x - wave().getX()) / wave().getWidth() * (v1 - v0)); }
    float toX(double t) const { return (float) (wave().getX() + (t - v0) / (v1 - v0) * wave().getWidth()); }
    void resized() override {
        drawB.setBounds(130, 14, 60, 30); eraseB.setBounds(194, 14, 60, 30); loadB.setBounds(266, 14, 110, 30);
        playB.setBounds(380, 14, 60, 30); loopB.setBounds(444, 14, 60, 30); recB.setBounds(508, 14, 60, 30); handB.setBounds(572, 14, 60, 30); followB.setBounds(636, 14, 74, 30); snapB.setBounds(714, 14, 64, 30);
        undoB.setBounds(getWidth() - 228, 14, 68, 30); redoB.setBounds(getWidth() - 154, 14, 68, 30); clearB.setBounds(getWidth() - 80, 14, 68, 30);
        for (int i = 0; i < 9; ++i) knob[i].setBounds(card(i).getX() + 4, card(i).getY() + 74, card(i).getWidth() - 8, 32);
    }
    void bars(juce::Graphics& g, juce::Rectangle<int> r, double from, double to, bool colour) {
        const int total = p.len, step = 5;
        for (int x = 0; x < r.getWidth(); x += step) {
            const double t = from + (to - from) * x / r.getWidth();
            const int a = (int) (t * total), n = juce::jmin(total - a, juce::jmax(1, (int) ((to - from) * total * step / r.getWidth())));
            if (n <= 0) continue;
            juce::Colour c(0xff5c5c60);
            if (colour) for (auto& b : p.blocks) if (t >= b.a && t <= b.b) c = juce::Colour(cols[b.f]);
            const float h = juce::jmin(1.0f, p.wet.getMagnitude(0, a, n)) * r.getHeight() * 0.8f + 2;
            g.setColour(c); g.fillRoundedRectangle((float) (r.getX() + x), r.getCentreY() - h / 2, 3.0f, h, 1.5f);
        }
    }
    double gridStep() const { return 60.0 / p.bpm * p.sr / 2 / juce::jmax(1, p.len.load()); } // 1/8 note
    double snap(double t) const { return snapB.getToggleState() ? juce::jlimit(0.0, 1.0, std::round(t / gridStep()) * gridStep()) : t; }
    juce::Colour colourAt(double t) const {
        juce::Colour c(0xff7d86c9);
        for (auto& b : p.blocks) if (t >= b.a && t <= b.b) c = juce::Colour(cols[b.f]);
        return c;
    }
    void track(juce::Graphics& g, juce::Rectangle<int> r) {
        const int total = p.len; const float mid = (float) r.getCentreY(), half = r.getHeight() * 0.47f;
        const double beat = gridStep() * 2, beatPx = beat / (v1 - v0) * r.getWidth();
        const int every = beatPx > 14 ? 1 : (beatPx * 4 > 14 ? 4 : 16);
        for (int i = (int) (v0 / beat) / every * every; i * beat <= v1; i += every) {
            const float x = toX(i * beat);
            g.setColour(juce::Colours::white.withAlpha(i % 4 == 0 ? 0.16f : 0.06f)); g.fillRect(x, (float) wave().getY(), 1.0f, (float) wave().getHeight());
            if (i % 4 == 0) { g.setColour(juce::Colours::grey); g.setFont(12.0f); g.drawText(juce::String(i / 4 + 1), (int) x + 4, wave().getY() + 4, 40, 14, juce::Justification::left); }
        }
        for (int x = 0; x < r.getWidth(); ++x) {
            const double t = v0 + (v1 - v0) * x / r.getWidth();
            const int a = (int) (t * total), n = juce::jmin(total - a, juce::jmax(1, (int) ((v1 - v0) * total / r.getWidth())));
            if (n <= 0) continue;
            const float* d = p.wet.getReadPointer(0, a);
            float pk = 0, sum = 0; int count = 0;
            for (int i = 0; i < n; i += juce::jmax(1, n / 64)) { const float v = std::abs(d[i]); pk = juce::jmax(pk, v); sum += v; ++count; }
            const float h = juce::jmin(1.0f, pk) * half + 0.5f, core = juce::jmin(1.0f, sum / count) * half;
            const auto c = colourAt(t);
            g.setColour(c.withAlpha(0.45f)); g.fillRect((float) (r.getX() + x), mid - h, 1.0f, h * 2);
            g.setColour(c.brighter(0.5f)); g.fillRect((float) (r.getX() + x), mid - core, 1.0f, core * 2 + 1);
        }
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff151516));
        g.setColour(juce::Colours::white); g.setFont(24.0f); g.drawText("lilbrush", 14, 14, 110, 30, juce::Justification::left);
        g.setColour(juce::Colour(0xff0d0d0e)); g.fillRoundedRectangle(wave().toFloat(), 8); g.fillRoundedRectangle(mini().toFloat(), 6);
        const int total = p.len;
        for (int i = 0; i < 9; ++i) {
            const auto c = card(i); int count = 0; for (auto& b : p.blocks) count += b.f == i;
            g.setColour(juce::Colour(0xff1b1b1d)); g.fillRoundedRectangle(c.toFloat(), 10);
            g.setColour(juce::Colour(i == cur ? cols[i] : 0xff2c2c2f)); g.drawRoundedRectangle(c.toFloat().reduced(1), 10, i == cur ? 2.0f : 1.0f);
            g.setColour(juce::Colour(cols[i])); g.fillEllipse((float) c.getRight() - 22, (float) c.getY() + 12, 10, 10);
            g.setColour(juce::Colours::white); g.setFont(15.0f); g.drawText(names[i], c.getX() + 12, c.getY() + 8, 100, 18, juce::Justification::left);
            g.setColour(juce::Colours::grey); g.setFont(12.0f);
            g.drawText(count ? juce::String(count) + (count == 1 ? " AREA" : " AREAS") : juce::String("OFF"), c.getX() + 12, c.getY() + 28, 100, 14, juce::Justification::left);
            g.drawText("MIX " + juce::String((int) (knob[i].getValue() * 100)) + "%", c.getX() + 12, c.getY() + 54, 90, 16, juce::Justification::left);
        }
        g.setFont(15.0f); g.setColour(juce::Colours::grey);
        if (total == 0) { g.drawText("Drop an audio file here, click LOAD AUDIO, or press REC and play in FL", wave(), juce::Justification::centred); return; }
        bars(g, mini(), 0, 1, true);
        g.setColour(juce::Colours::white); g.drawRect((float) (mini().getX() + v0 * mini().getWidth()), (float) mini().getY(), (float) ((v1 - v0) * mini().getWidth()), (float) mini().getHeight());
        g.reduceClipRegion(wave());
        auto block = [&](double a, double b, int f) {
            juce::Rectangle<float> r(toX(a), (float) wave().getY() + 24, toX(b) - toX(a), (float) wave().getHeight() - 72);
            g.setColour(juce::Colour(cols[f]).withAlpha(0.16f)); g.fillRect(r);
            g.setColour(juce::Colour(cols[f])); g.fillRect(r.withHeight(3));
            g.drawRect(r, 1.0f); g.fillRoundedRectangle(r.getX() - 2, r.getCentreY() - 16, 5, 32, 2); g.fillRoundedRectangle(r.getRight() - 3, r.getCentreY() - 16, 5, 32, 2);
            g.setFont(12.0f); g.drawText(names[f], r.reduced(6, 6), juce::Justification::topLeft);
        };
        for (auto& b : p.blocks) block(b.a, b.b, b.f);
        if (start >= 0) block(juce::jmin(start, end), juce::jmax(start, end), cur);
        track(g, wave().withTrimmedTop(24).withTrimmedBottom(48));
        for (int i = 0; i < 9; ++i) { g.setColour(juce::Colour(0xff1c1c1f)); g.fillRect(wave().getX(), wave().getBottom() - 44 + i * 5, wave().getWidth(), 1); }
        for (auto& b : p.blocks) { g.setColour(juce::Colour(cols[b.f])); g.fillRect(toX(b.a), (float) (wave().getBottom() - 45 + b.f * 5), toX(b.b) - toX(b.a), 3.0f); }
        if (hover >= 0) {
            g.setColour(juce::Colours::white.withAlpha(0.35f)); g.fillRect(hover, (float) wave().getY(), 1.0f, (float) wave().getHeight());
            g.setFont(12.0f); g.drawText(juce::String(toSong(hover) * total / p.sr, 2) + "s", (int) hover + 5, wave().getY() + 26, 60, 14, juce::Justification::left);
        }
        g.setColour(juce::Colours::white); g.fillRect(toX((double) p.pos / total), (float) wave().getY(), 1.5f, (float) wave().getHeight());
    }
    void mouseDown(const juce::MouseEvent& e) override {
        for (int i = 0; i < 9; ++i) if (card(i).contains(e.getPosition())) { cur = i; return; }
        if (p.len == 0) return;
        if (mini().contains(e.getPosition())) { mouseDrag(e); return; }
        if (!wave().contains(e.getPosition()) || p.rec) return;
        const double t = toSong(e.position.x);
        if (handB.getToggleState() || e.mods.isMiddleButtonDown()) { panning = true; panFrom = v0; followB.setToggleState(false, juce::dontSendNotification); return; }
        if (e.y < wave().getY() + 24) { seeking = true; p.pos = (int) (t * p.len); return; }
        if (e.mods.isRightButtonDown() || eraseB.getToggleState()) {
            for (int i = (int) p.blocks.size(); --i >= 0;)
                if (t >= p.blocks[i].a && t <= p.blocks[i].b) { p.blocks.erase(p.blocks.begin() + i); p.render(); break; }
            return;
        }
        for (int i = (int) p.blocks.size(); --i >= 0;) {
            if (std::abs(e.position.x - toX(p.blocks[i].a)) < 7) { edit = i; side = 0; return; }
            if (std::abs(e.position.x - toX(p.blocks[i].b)) < 7) { edit = i; side = 1; return; }
        }
        start = end = snap(t);
    }
    void mouseMove(const juce::MouseEvent& e) override {
        hover = wave().contains(e.getPosition()) ? e.position.x : -1;
        bool edge = false;
        for (auto& b : p.blocks) edge = edge || std::abs(e.position.x - toX(b.a)) < 7 || std::abs(e.position.x - toX(b.b)) < 7;
        setMouseCursor(handB.getToggleState() ? juce::MouseCursor::DraggingHandCursor : edge ? juce::MouseCursor::LeftRightResizeCursor : juce::MouseCursor::NormalCursor);
    }
    void mouseExit(const juce::MouseEvent&) override { hover = -1; }
    void mouseDrag(const juce::MouseEvent& e) override {
        if (panning) {
            const double span = v1 - v0;
            v0 = juce::jlimit(0.0, 1.0 - span, panFrom - (double) e.getDistanceFromDragStartX() / wave().getWidth() * span); v1 = v0 + span;
        }
        else if (seeking) p.pos = (int) (toSong(e.position.x) * p.len);
        else if (edit >= 0 && edit < (int) p.blocks.size()) {
            auto& b = p.blocks[edit]; const double t = snap(toSong(e.position.x));
            if (side == 0) b.a = juce::jmin(t, b.b - 0.001 * (v1 - v0)); else b.b = juce::jmax(t, b.a + 0.001 * (v1 - v0));
        }
        else if (start >= 0) end = snap(toSong(e.position.x));
        else if (mini().contains(e.getMouseDownPosition())) {
            const double span = v1 - v0;
            followB.setToggleState(false, juce::dontSendNotification);
            v0 = juce::jlimit(0.0, 1.0 - span, (double) (e.x - mini().getX()) / mini().getWidth() - span / 2); v1 = v0 + span;
        }
    }
    void mouseUp(const juce::MouseEvent&) override {
        if (start >= 0 && std::abs(end - start) > 0.002 * (v1 - v0)) { p.blocks.push_back({ juce::jmin(start, end), juce::jmax(start, end), cur }); p.redo.clear(); p.render(); }
        if (edit >= 0) p.render();
        start = -1; edit = -1; panning = seeking = false;
    }
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& w) override {
        if (e.mods.isShiftDown() || std::abs(w.deltaX) > std::abs(w.deltaY)) {
            const double width = v1 - v0, move = (w.deltaX != 0 ? w.deltaX : w.deltaY) > 0 ? -0.15 : 0.15;
            followB.setToggleState(false, juce::dontSendNotification);
            v0 = juce::jlimit(0.0, 1.0 - width, v0 + move * width); v1 = v0 + width; return;
        }
        const double c = toSong(e.position.x), rel = (c - v0) / (v1 - v0);
        const double span = juce::jlimit(0.01, 1.0, (v1 - v0) * (w.deltaY > 0 ? 0.8 : 1.25));
        v0 = juce::jlimit(0.0, 1.0 - span, c - rel * span); v1 = v0 + span;
    }
    void timerCallback() override { playB.setButtonText(p.preview ? "STOP" : "PLAY");
        for (int i = 0; i < 9; ++i) if (!knob[i].isMouseButtonDown()) knob[i].setValue(p.mix[i], juce::dontSendNotification);
        const int now = p.pos, total = p.len;
        if (total > 0 && now != lastPos && followB.getToggleState() && !panning && !seeking && start < 0) {
            const double t = (double) now / total, span = v1 - v0;
            if (t < v0 || t > v0 + span * 0.9) { v0 = juce::jlimit(0.0, 1.0 - span, t - span * 0.1); v1 = v0 + span; }
        }
        lastPos = now; repaint(); }
};
juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
