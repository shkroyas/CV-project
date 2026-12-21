// NoteCheck — one screen: live camera + on-device YOLO, verdict banner, speed line.
// Spec: mobile/README.md. Everything model-related comes from assets/models/models.json.

import 'package:flutter/services.dart' show rootBundle;
import 'package:material_ui/material_ui.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

import 'models_config.dart';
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
  final _voice = VoiceGuide();
  final _announcer = VoiceAnnouncer();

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
        _initialModelPath = _model.file;
        _smoother = VerdictSmoother(cfg.decision.smoothingFrames);
      });
    } catch (e) {
      setState(() => _loadError = 'Could not read models.json: $e');
    }
  }

  YOLOTask _taskOf(NoteModel m) =>
      YOLOTask.values.firstWhere((t) => t.name == m.task, orElse: () => YOLOTask.segment);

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

  void _onResult(List<YOLOResult> results) {
    final cfg = _config;
    if (cfg == null || !mounted) return;
    final v = noteVerdict(
      [for (final r in results) Detection(r.className, r.confidence)],
      _model.features,
      cfg.decision,
    );
    final smoothed = _smoother.add(v.verdict);
    final found = _model.features.where(v.features.containsKey).length;
    setState(() {
      _verdict = smoothed;
      _featuresFound = found;
    });
    final cue = _announcer.update(smoothed, DateTime.now());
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

  void _toggleVoice() {
    setState(() => _voice.enabled = !_voice.enabled);
    if (_voice.enabled) {
      _announcer.reset();
      _voice.say(_voice.lang == VoiceLang.ne ? 'आवाज खुला।' : 'Voice on.');
    }
  }

  void _onMetrics(YOLOPerformanceMetrics m) {
    if (!mounted) return;
    setState(() {
      _fps = m.fps;
      _ms = m.processingTimeMs;
    });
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
                label:
                    'Camera. Point the phone at the $_side of the note, about 20 centimetres away.',
                child: YOLOView(
                  modelPath: _initialModelPath,
                  task: _taskOf(_model),
                  controller: _controller,
                  confidenceThreshold: cfg.decision.confThreshold,
                  onResult: _onResult,
                  onPerformanceMetrics: _onMetrics,
                  onModelError: (e, path, _) {
                    if (mounted) {
                      ScaffoldMessenger.of(context)
                          .showSnackBar(SnackBar(content: Text('Model error ($path): $e')));
                    }
                  },
                ),
              ),
            ),
            _banner(),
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
