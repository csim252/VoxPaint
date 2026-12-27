#include <juce_audio_utils/juce_audio_utils.h>
struct Block { double a, b; int f; };
static const char* names[] = { "TAPE", "PHONE", "REVERSE", "THROW", "STUTTER" };
static const juce::uint32 cols[] = { 0xffffe04a, 0xffff9d3b, 0xff4f8cff, 0xffb56cff, 0xff3dff8b };

struct Proc : juce::AudioProcessor {
    juce::AudioBuffer<float> dry, wet;
    juce::SpinLock lock;
    std::atomic<bool> rec { false };
    std::atomic<int> len { 0 }, pos { 0 };
    std::atomic<double> bpm { 140.0 };
    double sr = 0;
    std::vector<Block> blocks;

    Proc() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo()).withOutput("Out", juce::AudioChannelSet::stereo())) {}
    void prepareToPlay(double r, int) override {
        if (r == sr) return;
        sr = r; len = 0; blocks.clear();
        dry.setSize(2, (int) (r * 240)); wet.setSize(2, (int) (r * 240)); dry.clear(); wet.clear();
    }
    void processBlock(juce::AudioBuffer<float>& io, juce::MidiBuffer&) override {
        auto* head = getPlayHead(); if (head == nullptr) return;
        auto p = head->getPosition(); if (!p || !p->getIsPlaying()) return;
        if (auto b = p->getBpm()) bpm = *b;
        auto t = p->getTimeInSamples(); if (!t) return;
        const auto s = *t; const int n = io.getNumSamples();
        if (s < 0 || s + n > dry.getNumSamples()) return;
        pos = (int) s;
        juce::SpinLock::ScopedTryLockType l(lock); if (!l.isLocked()) return;
        for (int c = 0; c < io.getNumChannels() && c < 2; ++c) {
            if (rec) { dry.copyFrom(c, (int) s, io, c, 0, n); wet.copyFrom(c, (int) s, io, c, 0, n); }
            else if (s + n <= len) io.copyFrom(c, 0, wet, c, (int) s, n);
        }
        if (rec) len = juce::jmax(len.load(), (int) s + n);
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
                        const float g = 0.75f * std::pow(0.6f, (float) e - 1) * (e % 2 == c ? 0.3f : 1.0f);
                        for (int i = 0; i < n && a + i + beat * e < total; ++i) d[a + i + beat * e] += x[i] * g;
                    }
                    continue;
                }
                if (blk.f == 4) { const int q = juce::jmax(1, beat / 4); for (int i = 0; i < n; ++i) y[i] = x[i % q]; }
                for (int i = 0; i < n; ++i) { const float w = juce::jmin(1.0f, i / 200.0f, (n - i) / 200.0f); d[a + i] = x[i] * (1 - w) + y[i] * w; }
            }
        const juce::SpinLock::ScopedLockType l(lock);
        wet.makeCopyOf(tmp, true);
    }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "VoxPaint"; }
    void releaseResources() override {}
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}
};

struct Editor : juce::AudioProcessorEditor, juce::Timer {
    Proc& p;
    juce::TextButton recB { "REC" }, undoB { "UNDO" }, clearB { "CLEAR" }, fx[5];
    int cur = 0; double v0 = 0, v1 = 1, start = -1, end = -1;
    Editor(Proc& o) : AudioProcessorEditor(o), p(o) {
        for (auto* b : { &recB, &undoB, &clearB }) addAndMakeVisible(b);
        recB.setClickingTogglesState(true);
        recB.setToggleState(p.rec, juce::dontSendNotification);
        recB.setColour(juce::TextButton::buttonOnColourId, juce::Colours::red);
        recB.onClick = [this] { p.rec = recB.getToggleState(); if (!p.rec) p.render(); };
        undoB.onClick = [this] { if (!p.blocks.empty()) p.blocks.pop_back(); p.render(); };
        clearB.onClick = [this] { p.blocks.clear(); p.render(); };
        for (int i = 0; i < 5; ++i) {
            addAndMakeVisible(fx[i]); fx[i].setButtonText(names[i]);
            fx[i].setRadioGroupId(1); fx[i].setClickingTogglesState(true);
            fx[i].setColour(juce::TextButton::buttonOnColourId, juce::Colour(cols[i]));
            fx[i].setColour(juce::TextButton::textColourOnId, juce::Colours::black);
            fx[i].onClick = [this, i] { cur = i; };
        }
        fx[0].setToggleState(true, juce::dontSendNotification);
        setSize(900, 420); startTimerHz(30);
    }
    juce::Rectangle<int> wave() const { return { 10, 50, getWidth() - 20, getHeight() - 110 }; }
    double toSong(float x) const { return juce::jlimit(0.0, 1.0, v0 + (x - wave().getX()) / wave().getWidth() * (v1 - v0)); }
    float toX(double t) const { return (float) (wave().getX() + (t - v0) / (v1 - v0) * wave().getWidth()); }
    void resized() override {
        recB.setBounds(10, 10, 80, 30); undoB.setBounds(getWidth() - 190, 10, 85, 30); clearB.setBounds(getWidth() - 95, 10, 85, 30);
        for (int i = 0; i < 5; ++i) fx[i].setBounds(10 + i * (getWidth() - 20) / 5, getHeight() - 50, (getWidth() - 20) / 5 - 6, 40);
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff151516));
        g.setColour(juce::Colours::white); g.setFont(22.0f); g.drawText("voxpaint", 105, 10, 200, 30, juce::Justification::left);
        const auto r = wave(); g.setColour(juce::Colour(0xff0d0d0e)); g.fillRect(r);
        g.reduceClipRegion(r);
        const int total = p.len;
        if (total == 0) { g.setColour(juce::Colours::grey); g.drawText("Press REC, then play the vocal in FL Studio", r, juce::Justification::centred); return; }
        auto block = [&](double a, double b, int f) { g.setColour(juce::Colour(cols[f]).withAlpha(0.3f)); g.fillRect(toX(a), (float) r.getY(), toX(b) - toX(a), (float) r.getHeight()); };
        for (auto& b : p.blocks) block(b.a, b.b, b.f);
        if (start >= 0) block(juce::jmin(start, end), juce::jmax(start, end), cur);
        g.setColour(juce::Colour(0xff8a8a90));
        for (int x = r.getX(); x < r.getRight(); x += 4) {
            const int a = (int) (toSong((float) x) * total), n = juce::jmin(total - a, juce::jmax(1, (int) ((v1 - v0) * total * 4 / r.getWidth())));
            if (n <= 0) continue;
            const float h = p.wet.getMagnitude(0, a, n) * r.getHeight();
            g.fillRect((float) x, r.getCentreY() - h / 2, 2.0f, h + 1);
        }
        g.setColour(juce::Colours::white); g.fillRect(toX((double) p.pos / total), (float) r.getY(), 2.0f, (float) r.getHeight());
    }
    void mouseDown(const juce::MouseEvent& e) override {
        if (!wave().contains(e.getPosition()) || p.len == 0 || p.rec) return;
        const double t = toSong(e.position.x);
        if (e.mods.isRightButtonDown()) {
            for (int i = (int) p.blocks.size(); --i >= 0;)
                if (t >= p.blocks[i].a && t <= p.blocks[i].b) { p.blocks.erase(p.blocks.begin() + i); p.render(); break; }
            return;
        }
        start = end = t;
    }
    void mouseDrag(const juce::MouseEvent& e) override { if (start >= 0) end = toSong(e.position.x); }
    void mouseUp(const juce::MouseEvent&) override {
        if (start >= 0 && std::abs(end - start) > 0.002 * (v1 - v0)) { p.blocks.push_back({ juce::jmin(start, end), juce::jmax(start, end), cur }); p.render(); }
        start = -1;
    }
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& w) override {
        const double c = toSong(e.position.x), rel = (c - v0) / (v1 - v0);
        const double span = juce::jlimit(0.01, 1.0, (v1 - v0) * (w.deltaY > 0 ? 0.8 : 1.25));
        v0 = juce::jlimit(0.0, 1.0 - span, c - rel * span); v1 = v0 + span;
    }
    void timerCallback() override { repaint(); }
};
juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
