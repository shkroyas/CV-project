// Same cases as the note_verdict checks in tests/test_pipeline_synthetic.py — keep them in sync.

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/models_config.dart';
import 'package:notecheck/verdict.dart';

void main() {
  const dec = Decision(confThreshold: 0.35, minFeatures: 2, fakeRatioThreshold: 0.5);
  const front = [
    'security_thread',
    'watermark',
    'see_through_register',
    'braille_mark',
    'emboss',
    'denomination_numeral',
  ];

  test('two features, fake outweighs genuine -> FAKE, ratio 0.6', () {
    final v = noteVerdict(
      const [
        Detection('security_thread_fake', 0.9),
        Detection('watermark_genuine', 0.6),
        Detection('watermark_fake', 0.3), // below threshold, ignored
      ],
      front,
      dec,
    );
    expect(v.verdict, Verdict.fake);
    expect(v.fakeRatio, closeTo(0.6, 1e-6));
  });

  test('one feature only -> UNCERTAIN', () {
    final v = noteVerdict(const [Detection('watermark_genuine', 0.9)], front, dec);
    expect(v.verdict, Verdict.uncertain);
    expect(v.fakeRatio, isNull);
  });

  test('genuine outweighs fake -> GENUINE', () {
    final v = noteVerdict(
      const [
        Detection('security_thread_genuine', 0.9),
        Detection('watermark_genuine', 0.8),
        Detection('emboss_fake', 0.5),
      ],
      front,
      dec,
    );
    expect(v.verdict, Verdict.genuine);
    expect(v.fakeRatio, closeTo(0.5 / 2.2, 1e-6));
    expect(v.missing, ['see_through_register', 'braille_mark', 'denomination_numeral']);
  });

  test('smoother: majority of last N, ties go to the most recent', () {
    final s = VerdictSmoother(5);
    expect(s.add(Verdict.genuine), Verdict.genuine);
    expect(s.add(Verdict.fake), Verdict.fake); // 1-1 tie -> most recent
    expect(s.add(Verdict.genuine), Verdict.genuine);
    expect(s.add(Verdict.fake), Verdict.fake);
    expect(s.add(Verdict.fake), Verdict.fake);
    for (var i = 0; i < 3; i++) {
      s.add(Verdict.genuine);
    }
    expect(s.add(Verdict.fake), Verdict.genuine); // last 5: F G G G F -> GENUINE
  });

  test('models.json parses and lists every side', () {
    final cfg = ModelsConfig.fromJsonString(File('assets/models/models.json').readAsStringSync());
    expect(cfg.models, isNotEmpty);
    for (final m in cfg.models) {
      expect(m.classes.length, m.features.length * 2);
      expect(File(m.file).existsSync(), isTrue, reason: m.file);
    }
    final d = cfg.denominations.first.key;
    expect(cfg.sidesFor(d).first, 'front');
  });
}
