import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/voice.dart';

void main() {
  final t0 = DateTime(2026, 12, 21, 14);
  DateTime at(int ms) => t0.add(Duration(milliseconds: ms));

  test('first phrase is said at once', () {
    final g = PhraseGate();
    expect(g.offer('50 rupees.', at(0)), '50 rupees.');
  });

  test('phrases inside the gap wait; only the latest is said when the gap is over', () {
    final g = PhraseGate(gap: const Duration(seconds: 3));
    g.offer('50 rupees.', at(0));
    expect(g.offer('No note.', at(500)), isNull);
    expect(g.offer('100 rupees.', at(1000)), isNull);
    expect(g.tick(at(2000)), isNull);
    expect(g.tick(at(3100)), '100 rupees.');
    expect(g.tick(at(3200)), isNull); // said once
  });

  test('the same phrase twice in a row is not repeated', () {
    final g = PhraseGate(gap: const Duration(seconds: 3));
    g.offer('No note.', at(0));
    expect(g.offer('No note.', at(5000)), isNull);
  });

  test('no-note phrase', () {
    expect(Phrases.noNote(VoiceLang.en), 'No note.');
    expect(Phrases.noNote(VoiceLang.ne), 'नोट छैन।');
  });
}
