// App-only safety layer on top of the shared verdict (verdict.dart = pipeline/common.py, unchanged).
// Ours, phone test 7 (21 Dec 2026): on a live phone genuine notes were called FAKE on weak evidence
// (one or two "fake" feature matches). Saying FAKE about a genuine note is the worst error, so the app
// says FAKE only with strong evidence; anything weaker is shown as "Hold steady" and the app suggests
// the other side. Thresholds: models.json decision.app_min_features_fake / app_fake_ratio.

import 'verdict.dart';

class PhoneRule {
  final int minFeaturesForFake;
  final double minFakeRatio;

  const PhoneRule({this.minFeaturesForFake = 3, this.minFakeRatio = 0.7});

  factory PhoneRule.fromJson(Map<String, dynamic> j) => PhoneRule(
    minFeaturesForFake: (j['app_min_features_fake'] as num?)?.toInt() ?? 3,
    minFakeRatio: (j['app_fake_ratio'] as num?)?.toDouble() ?? 0.7,
  );
}

Verdict phoneVerdict(NoteVerdict v, PhoneRule rule) {
  if (v.verdict != Verdict.fake) return v.verdict;
  final strong =
      v.features.length >= rule.minFeaturesForFake && (v.fakeRatio ?? 0) >= rule.minFakeRatio;
  return strong ? Verdict.fake : Verdict.uncertain;
}
