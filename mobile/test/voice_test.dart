import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/verdict.dart';
import 'package:notecheck/voice.dart';

void main() {
  final t0 = DateTime(2026, 12, 15, 10);
  DateTime at(int ms) => t0.add(Duration(milliseconds: ms));

  test('speaks once when a verdict settles, not every frame', () {
    final a = VoiceAnnouncer();
    expect(a.update(Verdict.genuine, at(0)), isNull); // not settled yet
    expect(a.update(Verdict.genuine, at(300)), isNull);
    expect(a.update(Verdict.genuine, at(700)), Cue.genuine);
    for (var ms = 800; ms < 20000; ms += 70) {
      expect(a.update(Verdict.genuine, at(ms)), isNull); // ~14 FPS, stays quiet
    }
  });

  test('a one-frame flicker is not announced', () {
    final a = VoiceAnnouncer();
    a.update(Verdict.genuine, at(0));
    expect(a.update(Verdict.genuine, at(700)), Cue.genuine);
    expect(a.update(Verdict.fake, at(5000)), isNull);
    expect(a.update(Verdict.genuine, at(5100)), isNull);
    expect(a.update(Verdict.genuine, at(6000)), isNull); // same as already spoken
  });

  test('a change is announced, but not within the minimum gap', () {
    final a = VoiceAnnouncer();
    a.update(Verdict.genuine, at(0));
    expect(a.update(Verdict.genuine, at(700)), Cue.genuine);
    a.update(Verdict.fake, at(1000));
    expect(a.update(Verdict.fake, at(1700)), isNull); // 1.0 s after last phrase
    expect(a.update(Verdict.fake, at(3300)), Cue.fake);
  });

  test('hold steady reminds with a flip hint while still uncertain', () {
    final a = VoiceAnnouncer();
    a.update(Verdict.uncertain, at(0));
    expect(a.update(Verdict.uncertain, at(700)), Cue.holdSteady);
    expect(a.update(Verdict.uncertain, at(5000)), isNull);
    expect(a.update(Verdict.uncertain, at(8800)), Cue.flip);
    expect(a.update(Verdict.uncertain, at(9000)), isNull);
  });

  test('reset after a side switch announces the verdict again', () {
    final a = VoiceAnnouncer();
    a.update(Verdict.genuine, at(0));
    expect(a.update(Verdict.genuine, at(700)), Cue.genuine);
    a.reset();
    a.update(Verdict.genuine, at(4000));
    expect(a.update(Verdict.genuine, at(4700)), Cue.genuine);
  });

  test('phrases exist in both languages', () {
    for (final l in VoiceLang.values) {
      for (final v in Verdict.values) {
        expect(Phrases.verdict(l, v, 5, 6), isNotEmpty);
      }
      expect(Phrases.flip(l), isNotEmpty);
    }
    expect(Phrases.verdict(VoiceLang.en, Verdict.genuine, 5, 6), 'Genuine. 5 of 6 features.');
  });

  test('FAKE needs longer, steadier evidence than GENUINE (phone test 5: "fake" said too hastily)', () {
    final a = VoiceAnnouncer(
      settle: const Duration(milliseconds: 1000),
      fakeSettle: const Duration(milliseconds: 3000),
    );
    expect(a.update(Verdict.fake, at(0)), isNull);
    expect(a.update(Verdict.fake, at(1500)), isNull); // genuine would be said by now, fake not yet
    expect(a.update(Verdict.fake, at(3100)), Cue.fake);

    final b = VoiceAnnouncer(
      settle: const Duration(milliseconds: 1000),
      fakeSettle: const Duration(milliseconds: 3000),
    );
    b.update(Verdict.genuine, at(0));
    expect(b.update(Verdict.genuine, at(1100)), Cue.genuine);
    // a short burst of FAKE frames is never announced
    expect(b.update(Verdict.fake, at(5000)), isNull);
    expect(b.update(Verdict.fake, at(6500)), isNull);
    expect(b.update(Verdict.genuine, at(7000)), isNull);
  });
}
