// NoteCheck — one screen: live camera + on-device YOLO, verdict banner, speed line.
// Spec: mobile/README.md and docs/denomination.md. Everything model-related comes from assets/models/models.json.
// Flow (ours): the note classifier names the note; Rs 1000 then switches to the front/back genuine/fake check.

import 'package:flutter/services.dart' show HapticFeedback, rootBundle;
import 'package:material_ui/material_ui.dart';
import 'package:speech_to_text/speech_to_text.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

import 'commands.dart';

import 'denomination.dart';
import 'models_config.dart';
import 'phone_rule.dart';
import 'stream_parse.dart';
import 'verdict.dart';
import 'voice.dart';

void main() => runApp(const NoteCheckApp());

class NoteCheckApp extends StatelessWidget {
  const NoteCheckApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'NoteCheck',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(colorSchemeSeed: Colors.teal, brightness: Brightness.dark),
    home: const CheckScreen(),
  );
}

class CheckScreen extends StatefulWidget {
  const CheckScreen({super.key});

  @override
  State<CheckScreen> createState() => _CheckScreenState();
}

class _CheckScreenState extends State<CheckScreen> {
  final _controller = YOLOViewController();

  ModelsConfig? _config;
  String? _loadError;
  late String _denom;
  late String _side;
  late NoteModel _model;
  late String _initialModelPath; // YOLOView keeps this; later changes go through switchModel
  late VerdictSmoother _smoother;
  NoteFlow?
  _flow; // null: models.json has no classifier, the app starts in the check (old behaviour)
  NoteClass? _note; // value named by the classifier
  final _voice = VoiceGuide();
  // calmer than the defaults (phone test 2: "too responsive"): verdict must hold 1 s, 3.5 s between phrases
  final _announcer = VoiceAnnouncer(
    settle: const Duration(milliseconds: 1000),
    fakeSettle: const Duration(milliseconds: 3000), // phone test 5: "fake" was said too hastily
    minGap: const Duration(milliseconds: 3500),
  );
  final _gate = PhraseGate(); // note names: at most one phrase per 3 s, latest wins
  final _speech = SpeechToText(); // phone's own recogniser, for voice commands (ours)
  bool _listening = false;
  String _heard = ''; // what the recogniser understood, shown on screen

  Verdict _verdict = Verdict.uncertain;
  int _featuresFound = 0;
  double _fps = 0;
  double _ms = 0;

  @override
  void initState() {
    super.initState();
    _loadConfig();
    _voice.init();
  }

  @override
  void dispose() {
    _speech.cancel();
    _voice.dispose();
    super.dispose();
  }

  Future<void> _loadConfig() async {
    try {
      final cfg = ModelsConfig.fromJsonString(
        await rootBundle.loadString('assets/models/models.json'),
      );
      final denom = cfg.denominations.first.key;
      final side = cfg.sidesFor(denom).first;
      setState(() {
        _config = cfg;
        _denom = denom;
        _side = side;
        _model = cfg.find(denom, side)!;
        // at least 12 frames (≈1 s at 12 FPS): 5 flickered on the phone (ours)
        _smoother = VerdictSmoother(
          cfg.decision.smoothingFrames < 12 ? 12 : cfg.decision.smoothingFrames,
        );
        // scan only when asked: Scan button or 'scan' (phone test 4)
        _flow = cfg.classifier == null ? null : NoteFlow(cfg, scanOnRequest: true);
        _initialModelPath = cfg.classifier?.file ?? _model.file;
      });
      if (_flow != null) _voice.say(Phrases.askScan(_voice.lang));
    } catch (e) {
      setState(() => _loadError = 'Could not read models.json: $e');
    }
  }

  YOLOTask _task(String name) =>
      YOLOTask.values.firstWhere((t) => t.name == name, orElse: () => YOLOTask.segment);
  YOLOTask _taskOf(NoteModel m) => _task(m.task);

  bool get _identifying => _flow != null && _flow!.mode != FlowMode.check; // classifier loaded
  bool get _scanning => _flow?.mode == FlowMode.identify;

  Future<void> _select(String denom, String side) async {
    final cfg = _config!;
    final m = cfg.find(denom, side) ?? cfg.find(denom, cfg.sidesFor(denom).first)!;
    setState(() {
      _denom = m.denom;
      _side = m.side;
      _model = m;
      _smoother.reset();
      _verdict = Verdict.uncertain;
      _featuresFound = 0;
    });
    _announcer.reset();
    _announcer.markSpoken(DateTime.now());
    _voice.say(Phrases.side(_voice.lang, m.side));
    await _controller.switchModel(m.file, _taskOf(m)); // camera keeps running
  }

  void _onStream(Map<String, dynamic> event) {
    if (_config == null || !mounted) return;
    final frame = parseStream(event);
    if (frame.fps != null || frame.ms != null) {
      _fps = frame.fps ?? _fps;
      _ms = frame.ms ?? _ms;
    }
    final now = DateTime.now();
    final flow = _flow;
    if (flow != null && flow.mode == FlowMode.identify) {
      final top = frame.top1;
      final ev = flow.onClassified(top?.className, top?.confidence ?? 0, now);
      setState(() {});
      if (ev != null) _onFlow(ev);
      final waiting = _gate.tick(now);
      if (waiting != null) _voice.say(waiting);
      return;
    }
    if (flow != null && flow.mode == FlowMode.idle) {
      // idle (waiting for Scan/Check): the classifier still runs, but its output is NOT a check result.
      // Bug found on the phone: idle frames went into the genuine/fake verdict and the app kept saying
      // "Hold steady" / "try flipping the note" every few seconds.
      setState(() {});
      final waiting = _gate.tick(now);
      if (waiting != null) _voice.say(waiting);
      return;
    }
    _onDetections(frame.detections);
    final ev = flow?.onCheckFrame(frame.detections.length, now);
    if (ev != null) _onFlow(ev);
  }

  Future<void> _onFlow(FlowEvent ev) async {
    final cfg = _config!;
    switch (ev) {
      case NamedNote(:final note, :final checkable):
        setState(() => _note = note);
        HapticFeedback.selectionClick();
        _sayGated(
          checkable
              ? Phrases.offerCheck(_voice.lang, note)
              : Phrases.note(_voice.lang, note, checkable: false, checked: cfg.checkedValues),
        );
      case StartCheck(:final note, :final denom, :final side):
        final m = cfg.find(denom, side)!;
        setState(() {
          _note = note;
          _denom = denom;
          _side = side;
          _model = m;
          _smoother.reset();
          _verdict = Verdict.uncertain;
          _featuresFound = 0;
        });
        _announcer.reset();
        _announcer.markSpoken(DateTime.now()); // the next verdict waits until this phrase is done
        HapticFeedback.mediumImpact();
        _gate.spokeElsewhere(DateTime.now());
        _voice.say(
          Phrases.note(_voice.lang, note, checkable: true, checked: cfg.checkedValues, side: side),
        );
        await _controller.switchModel(m.file, _taskOf(m));
      case MultipleNotes():
        setState(() => _note = cfg.classifier!.classes.firstWhere((c) => c.multiple));
        HapticFeedback.selectionClick();
        _sayGated(Phrases.multiple(_voice.lang));
      case NoNote():
        setState(() => _note = null); // banner back to "Show a note"
        _sayGated(Phrases.noNote(_voice.lang));
      case NothingFound():
        setState(() => _note = null);
        _voice.say(Phrases.nothingFound(_voice.lang));
      case BackToIdentify():
        await _toIdentify();
    }
  }

  /// "Check" button or voice command: the genuine/fake check only starts when asked.
  Future<void> _startCheck() async {
    final ev = _flow?.requestCheck(DateTime.now());
    if (ev == null) {
      _voice.say(Phrases.noSide(_voice.lang, _config!.checkedValues));
      return;
    }
    await _onFlow(ev);
  }

  void _sayGated(String text) {
    final now = _gate.offer(text, DateTime.now());
    if (now != null) _voice.say(now);
  }

  /// "New note" button, or the Rs 1000 model saw nothing for a while.
  Future<void> _toIdentify() async {
    final cls = _config!.classifier!;
    _flow!.newNote();
    setState(() {
      _note = null;
      _verdict = Verdict.uncertain;
      _featuresFound = 0;
    });
    _voice.say(Phrases.askScan(_voice.lang));
    await _controller.switchModel(cls.file, _task(cls.task));
  }

  /// Scan button or 'scan' command: look for one note now (leaves the check first if needed).
  Future<void> _scan() async {
    final flow = _flow;
    if (flow == null) return;
    if (flow.mode == FlowMode.check) {
      final cls = _config!.classifier!;
      flow.newNote();
      await _controller.switchModel(cls.file, _task(cls.task));
    }
    flow.startScan(DateTime.now());
    setState(() => _note = null);
    _gate.spokeElsewhere(DateTime.now());
    HapticFeedback.selectionClick();
    _voice.say(Phrases.scanning(_voice.lang));
  }

  void _onDetections(List<Detection> detections) {
    final cfg = _config!;
    final v = noteVerdict(detections, _model.features, cfg.decision);
    // app-only: weak FAKE evidence counts as "not sure" (phone test 7, lib/phone_rule.dart)
    final smoothed = _smoother.add(phoneVerdict(v, cfg.phoneRule));
    final found = _model.features.where(v.features.containsKey).length;
    final cue = _announcer.update(smoothed, DateTime.now());
    setState(() {
      // the banner shows only verdicts that held long enough to be announced (no flashing "FAKE")
      if (cue == Cue.genuine) _verdict = Verdict.genuine;
      if (cue == Cue.fake) _verdict = Verdict.fake;
      if (cue == Cue.holdSteady) _verdict = Verdict.uncertain;
      _featuresFound = found;
    });
    if (cue != null) {
      _voice.cue(cue, found: found, total: _model.features.length);
    }
  }

  Future<void> _toggleLang() async {
    final next = _voice.lang == VoiceLang.en ? VoiceLang.ne : VoiceLang.en;
    final ok = await _voice.setLang(next);
    if (!mounted) return;
    if (!ok) {
      const msg = 'No Nepali voice on this phone. Install it in Settings, Text-to-speech.';
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text(msg)));
      _voice.say(msg);
      return;
    }
    setState(() {});
    _announcer.reset(); // say the current verdict again in the new language
  }

  /// Mic button: listen once (stops by itself), then act on the command. See lib/commands.dart.
  Future<void> _listen() async {
    if (_listening) {
      await _speech.stop();
      return;
    }
    await _voice.stop(); // don't hear our own voice
    final ok = await _speech.initialize(
      onStatus: (s) {
        if (mounted && (s == 'done' || s == 'notListening')) setState(() => _listening = false);
      },
      onError: (_) {
        if (mounted) setState(() => _listening = false);
      },
    );
    if (!ok) {
      _voice.say('Voice commands need the microphone and Google speech recognition.');
      return;
    }
    HapticFeedback.selectionClick();
    setState(() => _listening = true);
    await _speech.listen(
      onResult: (r) {
        if (r.finalResult) {
          setState(() => _heard = r.recognizedWords);
          _onCommand(firstCommand(r.alternates.map((a) => a.recognizedWords)));
        }
      },
      listenOptions: SpeechListenOptions(
        localeId: speechLocale(nepali: _voice.lang == VoiceLang.ne),
        listenFor: const Duration(seconds: 6),
        pauseFor: const Duration(seconds: 2),
        partialResults: false,
        listenMode: ListenMode.confirmation,
      ),
    );
  }

  Future<void> _onCommand(Command? c) async {
    if (!mounted) return;
    setState(() => _listening = false);
    final cfg = _config!;
    switch (c) {
      case null:
        _voice.say(Phrases.notUnderstood(_voice.lang));
      case Command.newNote || Command.scan:
        if (_flow != null) {
          await _scan();
        } else {
          _voice.say(Phrases.showNote(_voice.lang));
        }
      case Command.front || Command.back:
        final side = c == Command.front ? 'front' : 'back';
        if (_identifying || !cfg.sidesFor(_denom).contains(side)) {
          _voice.say(Phrases.noSide(_voice.lang, cfg.checkedValues));
        } else {
          await _select(_denom, side); // also says "Front side." / "Back side."
        }
      case Command.repeat:
        final t = _voice.lastText;
        _voice.say(t ?? Phrases.showNote(_voice.lang));
      case Command.nepali:
        if (_voice.lang != VoiceLang.ne) await _toggleLang();
      case Command.english:
        if (_voice.lang != VoiceLang.en) await _toggleLang();
      case Command.voiceOff:
        if (_voice.enabled) _toggleVoice();
      case Command.check:
        await _startCheck();
      case Command.voiceOn:
        if (!_voice.enabled) _toggleVoice();
    }
  }

  void _toggleVoice() {
    setState(() => _voice.enabled = !_voice.enabled);
    if (_voice.enabled) {
      _announcer.reset();
      _voice.say(_voice.lang == VoiceLang.ne ? 'आवाज खुला।' : 'Voice on.');
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_loadError != null) {
      return Scaffold(
        body: Center(child: Text(_loadError!, textAlign: TextAlign.center)),
      );
    }
    final cfg = _config;
    if (cfg == null) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            _topBar(cfg),
            Expanded(
              child: Semantics(
                label: _identifying
                    ? 'Camera. Hold a note about 20 centimetres in front of the phone.'
                    : 'Camera. Point the phone at the $_side of the note, about 20 centimetres away.',
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    YOLOView(
                      modelPath: _initialModelPath,
                      task: cfg.classifier == null ? _taskOf(_model) : _task(cfg.classifier!.task),
                      controller: _controller,
                      confidenceThreshold: cfg.decision.confThreshold,
                      // onStreamingData, not onResult: classify results never reach onResult (lib/stream_parse.dart)
                      streamingConfig: const YOLOStreamingConfig(),
                      onStreamingData: _onStream,
                      onModelError: (e, path, _) {
                        if (mounted) {
                          ScaffoldMessenger.of(context)
                              .showSnackBar(SnackBar(content: Text('Model error ($path): $e')));
                        }
                      },
                    ),
                    // Where to hold the note (ours): the front/back models work best when the note fills
                    // most of the frame width, upright, as in their training images.
                    if (!_identifying) const IgnorePointer(child: _NoteFrame()),
                  ],
                ),
              ),
            ),
            _identifying ? _noteBanner(cfg) : _banner(),
            _buttons(),
            if (_heard.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Text('Heard: "$_heard"', style: const TextStyle(color: Colors.white70)),
              ),
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 6),
              child: ExcludeSemantics(
                child: Text(
                  '${_fps.toStringAsFixed(0)} FPS · ${_ms.toStringAsFixed(0)} ms',
                  style: const TextStyle(fontFeatures: [FontFeature.tabularFigures()]),
                ),
              ),
            ),
            const Padding(
              padding: EdgeInsets.only(bottom: 6, left: 16, right: 16),
              child: Text(
                'Student prototype — not an official counterfeit check.',
                style: TextStyle(fontSize: 11, color: Colors.white60),
                textAlign: TextAlign.center,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _topBar(ModelsConfig cfg) => Padding(
    padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
    child: Row(
      children: [
        if (_flow != null)
          Semantics(
            label: 'Note value',
            child: Text(
              _note?.label ?? 'Identify note',
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
            ),
          )
        else
          Semantics(
            label: 'Note value',
            child: DropdownButton<String>(
              value: _denom,
              items: [
                for (final d in cfg.denominations)
                  DropdownMenuItem(value: d.key, child: Text(d.value)),
              ],
              onChanged: (d) {
                if (d != null && d != _denom) _select(d, _side);
              },
            ),
          ),
        const Spacer(),
        IconButton(
          tooltip: _voice.enabled ? 'Turn voice off' : 'Turn voice on',
          icon: Icon(_voice.enabled ? Icons.volume_up : Icons.volume_off),
          onPressed: _toggleVoice,
        ),
        TextButton(
          onPressed: _toggleLang,
          child: Semantics(
            label: _voice.lang == VoiceLang.en
                ? 'Voice language English. Double tap for Nepali.'
                : 'Voice language Nepali. Double tap for English.',
            excludeSemantics: true,
            child: Text(_voice.lang == VoiceLang.en ? 'EN' : 'ने'),
          ),
        ),
        if (!_identifying)
          SegmentedButton<String>(
            segments: [
              for (final s in cfg.sidesFor(_denom))
                ButtonSegment(
                  value: s,
                  label: Text(
                    s[0].toUpperCase() + s.substring(1),
                    semanticsLabel: '${s[0].toUpperCase()}${s.substring(1)} side of the note',
                  ),
                ),
            ],
            selected: {_side},
            onSelectionChanged: (s) {
              if (s.first != _side) _select(_denom, s.first);
            },
          ),
      ],
    ),
  );

  /// Identify mode: which note it is. Neutral colour: no genuine/fake verdict for these notes.
  Widget _noteBanner(ModelsConfig cfg) {
    final note = _note;
    final title = note?.label ?? (_scanning ? 'Scanning…' : 'Tap Scan');
    final canCheck = _flow?.canCheck ?? false;
    final sub = note == null
        ? ''
        : note.multiple
        ? 'Show one note at a time'
        : (canCheck ? 'Tap Check to test it' : '');
    return Semantics(
      label: note == null ? 'Show a note to the camera.' : '$title. $sub',
      excludeSemantics: true,
      child: Container(
        width: double.infinity,
        margin: const EdgeInsets.fromLTRB(16, 10, 16, 0),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        decoration: BoxDecoration(
          color: Colors.blueGrey.shade700,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Row(
          children: [
            Text(
              title,
              style: const TextStyle(
                fontSize: 22,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const Spacer(),
            Flexible(
              child: Text(
                sub,
                textAlign: TextAlign.right,
                style: const TextStyle(fontSize: 14, color: Colors.white),
              ),
            ),
          ],
        ),
      ),
    );
  }

  /// Big buttons: voice command (always) and New note (in the check).
  Widget _buttons() => Padding(
    padding: const EdgeInsets.fromLTRB(16, 10, 16, 0),
    child: SizedBox(
      height: 56,
      child: Row(
        children: [
          Expanded(
            child: FilledButton.tonalIcon(
              onPressed: _listen,
              icon: Icon(_listening ? Icons.hearing : Icons.mic),
              label: Text(
                _listening ? 'Listening…' : 'Voice',
                style: const TextStyle(fontSize: 16),
                maxLines: 1,
                softWrap: false,
                semanticsLabel: _listening ? 'Listening. Say a command.' : 'Voice command. Say scan, check, new note, front, back, repeat, Nepali or English.',
              ),
            ),
          ),
          if (_flow != null && _identifying) ...[
            const SizedBox(width: 10),
            Expanded(
              child: FilledButton.icon(
                onPressed: _scanning ? null : _scan,
                icon: Icon(_scanning ? Icons.hourglass_top : Icons.search),
                label: Text(
                  _scanning ? 'Scanning' : 'Scan',
                  style: const TextStyle(fontSize: 16),
                  maxLines: 1,
                  softWrap: false,
                  semanticsLabel: _scanning ? 'Scanning for a note' : 'Scan for a note',
                ),
              ),
            ),
          ],
          if (_flow != null && _identifying && _flow!.canCheck) ...[
            const SizedBox(width: 10),
            Expanded(
              child: FilledButton.icon(
                onPressed: _startCheck,
                icon: const Icon(Icons.verified_outlined),
                label: Text(
                  'Check',
                  style: const TextStyle(fontSize: 16),
                  maxLines: 1,
                  softWrap: false,
                  semanticsLabel: 'Check if this ${_note?.label ?? 'note'} is genuine',
                ),
              ),
            ),
          ],
          if (_flow != null && !_identifying) ...[
            const SizedBox(width: 10),
            Expanded(
              child: FilledButton.icon(
                onPressed: _toIdentify,
                icon: const Icon(Icons.refresh),
                label: const Text('New note', style: TextStyle(fontSize: 18)),
              ),
            ),
          ],
        ],
      ),
    ),
  );

  Widget _banner() {
    final (label, color) = switch (_verdict) {
      Verdict.genuine => ('GENUINE', Colors.green.shade700),
      Verdict.fake => ('FAKE', Colors.red.shade700),
      Verdict.uncertain => ('Hold steady', Colors.amber.shade800),
    };
    final spoken = switch (_verdict) {
      Verdict.genuine =>
        'Genuine note. $_featuresFound of ${_model.features.length} security features found.',
      Verdict.fake => 'Warning, fake note.',
      Verdict.uncertain => 'Checking. Hold the note steady.',
    };
    return Semantics(
      label: spoken,
      excludeSemantics: true,
      // Not a live region: the app's own voice already speaks changes; TalkBack would say it twice.
      child: Container(
        width: double.infinity,
        margin: const EdgeInsets.fromLTRB(16, 10, 16, 0),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(12)),
        child: Row(
          children: [
            Text(
              label,
              style: const TextStyle(
                fontSize: 22,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const Spacer(),
            Text(
              '$_featuresFound/${_model.features.length} features',
              style: const TextStyle(fontSize: 16, color: Colors.white),
            ),
          ],
        ),
      ),
    );
  }
}

/// Note-shaped outline (aspect 2.13, 90 % of the width) with a short hint, shown during the Rs 1000 check.
class _NoteFrame extends StatelessWidget {
  const _NoteFrame();

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, c) {
      final w = c.maxWidth * 0.9;
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: w,
              height: w / 2.13,
              decoration: BoxDecoration(
                border: Border.all(color: Colors.white70, width: 3),
                borderRadius: BorderRadius.circular(8),
              ),
            ),
            const SizedBox(height: 8),
            const ExcludeSemantics(
              child: Text(
                'Note sideways: long edge left to right, fill the frame',
                style: TextStyle(color: Colors.white, shadows: [Shadow(blurRadius: 4)]),
              ),
            ),
          ],
        ),
      );
    },
  );
}
