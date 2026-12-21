import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/phone_rule.dart';
import 'package:notecheck/verdict.dart';

void main() {
  const dec = Decision();
  final feats = ['security_thread', 'watermark', 'see_through_register', 'denomination_numeral'];
  NoteVerdict v(List<Detection> d) => noteVerdict(d, feats, dec);

  test('weak FAKE (2 features, ratio 0.55) is not said on the phone: not sure', () {
    final r = v([
      const Detection('watermark_fake', 0.6),
      const Detection('security_thread_genuine', 0.5),
    ]);
    expect(r.verdict, Verdict.fake); // the shared rule (same as Python) says fake
    expect(
      phoneVerdict(r, const PhoneRule()),
      Verdict.uncertain,
    ); // the app wants stronger evidence
  });

  test('strong FAKE (3 features, ratio >= 0.7) is said', () {
    final r = v([
      const Detection('watermark_fake', 0.8),
      const Detection('security_thread_fake', 0.7),
      const Detection('see_through_register_genuine', 0.4),
    ]);
    expect(phoneVerdict(r, const PhoneRule()), Verdict.fake);
  });

  test('GENUINE and UNCERTAIN pass through unchanged', () {
    final g = v([
      const Detection('watermark_genuine', 0.8),
      const Detection('security_thread_genuine', 0.7),
    ]);
    expect(phoneVerdict(g, const PhoneRule()), Verdict.genuine);
    expect(
      phoneVerdict(v([const Detection('watermark_fake', 0.9)]), const PhoneRule()),
      Verdict.uncertain,
    );
  });

  test('thresholds can be set from models.json (decision.app_*)', () {
    final r = PhoneRule.fromJson({'app_min_features_fake': 2, 'app_fake_ratio': 0.5});
    expect((r.minFeaturesForFake, r.minFakeRatio), (2, 0.5));
    final d = PhoneRule.fromJson(const {});
    expect((d.minFeaturesForFake, d.minFakeRatio), (3, 0.7));
  });
}
