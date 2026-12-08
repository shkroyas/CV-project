// Note-level verdict: port of pipeline/common.py::note_verdict.
// Change both together and keep their unit tests on the same cases
// (tests/test_pipeline_synthetic.py <-> mobile/test/verdict_test.dart).

/// One detection from the model: class name `<feature>_<genuine|fake>` + confidence.
class Detection {
  final String className;
  final double confidence;
  const Detection(this.className, this.confidence);
}

/// Thresholds from the `decision` block of models.json (config/features.json).
class Decision {
  final double confThreshold;
  final int minFeatures;
  final double fakeRatioThreshold;
  final int smoothingFrames;

  const Decision({
    this.confThreshold = 0.35,
    this.minFeatures = 2,
    this.fakeRatioThreshold = 0.5,
    this.smoothingFrames = 5,
  });

  factory Decision.fromJson(Map<String, dynamic> j) => Decision(
        confThreshold: (j['conf_threshold'] as num?)?.toDouble() ?? 0.35,
        minFeatures: (j['min_features'] as num?)?.toInt() ?? 2,
        fakeRatioThreshold: (j['fake_ratio_threshold'] as num?)?.toDouble() ?? 0.5,
        smoothingFrames: (j['smoothing_frames'] as num?)?.toInt() ?? 5,
      );
}

enum Verdict { genuine, fake, uncertain }

/// Best detection of one feature: whether it looked genuine or fake, and how sure.
class FeatureResult {
  final String auth; // "genuine" or "fake"
  final double conf;
  const FeatureResult(this.auth, this.conf);
}

class NoteVerdict {
  final Verdict verdict;
  final double? fakeRatio; // null when UNCERTAIN
  final double fakeScore;
  final double genuineScore;
  final Map<String, FeatureResult> features;
  final List<String> missing;

  const NoteVerdict({
    required this.verdict,
    required this.fakeRatio,
    required this.fakeScore,
    required this.genuineScore,
    required this.features,
    required this.missing,
  });
}

/// For every feature keep the most confident detection (genuine or fake variant).
/// fakeScore = sum of confidences of features whose best variant is *_fake; genuineScore likewise.
///   UNCERTAIN if fewer than minFeatures distinct features were found,
///   FAKE if fakeScore / (fakeScore + genuineScore) >= fakeRatioThreshold,
///   GENUINE otherwise.
NoteVerdict noteVerdict(
    List<Detection> detections, List<String> expectedFeatures, Decision decision) {
  final best = <String, FeatureResult>{};
  for (final d in detections) {
    if (d.confidence < decision.confThreshold) continue;
    // like Python's rpartition('_'): feature names contain underscores themselves
    final i = d.className.lastIndexOf('_');
    final feat = i < 0 ? '' : d.className.substring(0, i);
    final auth = i < 0 ? d.className : d.className.substring(i + 1);
    final cur = best[feat];
    if (cur == null || d.confidence > cur.conf) {
      best[feat] = FeatureResult(auth, d.confidence);
    }
  }
  var fake = 0.0, gen = 0.0;
  for (final r in best.values) {
    if (r.auth == 'fake') fake += r.conf;
    if (r.auth == 'genuine') gen += r.conf;
  }
  final missing = [for (final f in expectedFeatures) if (!best.containsKey(f)) f];

  Verdict verdict;
  double? ratio;
  if (best.length < decision.minFeatures) {
    verdict = Verdict.uncertain;
  } else {
    ratio = (fake + gen) > 0 ? fake / (fake + gen) : 0.0;
    verdict = ratio >= decision.fakeRatioThreshold ? Verdict.fake : Verdict.genuine;
  }
  return NoteVerdict(
    verdict: verdict,
    fakeRatio: ratio,
    fakeScore: fake,
    genuineScore: gen,
    features: best,
    missing: missing,
  );
}

/// Majority vote over the last N per-frame verdicts so the banner doesn't flicker.
/// Ties go to the most recent of the tied verdicts.
class VerdictSmoother {
  final int frames;
  final List<Verdict> _recent = [];

  VerdictSmoother(this.frames);

  Verdict add(Verdict v) {
    _recent.add(v);
    if (_recent.length > frames) _recent.removeAt(0);
    final counts = <Verdict, int>{};
    for (final x in _recent) {
      counts[x] = (counts[x] ?? 0) + 1;
    }
    final top = counts.values.reduce((a, b) => a > b ? a : b);
    return _recent.lastWhere((x) => counts[x] == top);
  }

  void reset() => _recent.clear();
}
