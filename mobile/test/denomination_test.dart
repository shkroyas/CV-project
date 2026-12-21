import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/denomination.dart';
import 'package:notecheck/models_config.dart';
import 'package:notecheck/stream_parse.dart';
import 'package:notecheck/voice.dart';

// models.json as written by pipeline/d03_denom_export.py (classes in model order) + s07_export.py.
final _json = jsonEncode({
  'decision': {
    'conf_threshold': 0.35,
    'min_features': 2,
    'fake_ratio_threshold': 0.5,
    'smoothing_frames': 5,
  },
  'models': [
    {
      'id': 'rs1000_front',
      'denom': 'rs1000',
      'label': 'Rs 1000',
      'side': 'front',
      'file': 'assets/models/rs1000_front.tflite',
      'task': 'segment',
      'features': ['watermark', 'emboss'],
    },
    {
      'id': 'rs1000_back',
      'denom': 'rs1000',
      'label': 'Rs 1000',
      'side': 'back',
      'file': 'assets/models/rs1000_back.tflite',
      'task': 'segment',
      'features': ['watermark'],
    },
  ],
  'classifier': {
    'id': 'denom_cls',
    'file': 'assets/models/denom_cls.tflite',
    'task': 'classify',
    'imgsz': 224,
    'min_conf': 0.6,
    'window': 5,
    'votes': 4,
    'classes': [
      {'name': 'fifty', 'label': 'Rs 50', 'value': 50, 'denom': null},
      {'name': 'five', 'label': 'Rs 5', 'value': 5, 'denom': null},
      {'name': 'fivehundred', 'label': 'Rs 500', 'value': 500, 'denom': null},
      {'name': 'thousand', 'label': 'Rs 1000', 'value': 1000, 'denom': 'rs1000'},
      {'name': 'none', 'label': 'No note', 'value': 0, 'denom': null, 'none': true},
      {'name': 'multiple', 'label': 'Multiple notes', 'value': -1, 'denom': null, 'multiple': true},
    ],
  },
});

void main() {
  final cfg = ModelsConfig.fromJsonString(_json);
  final cls = cfg.classifier!;
  final t0 = DateTime(2026, 12, 21, 10);
  DateTime at(int ms) => t0.add(Duration(milliseconds: ms));

  group('models.json classifier block', () {
    test('parses classes, thresholds and which notes have a fake check', () {
      expect(cls.file, 'assets/models/denom_cls.tflite');
      expect(cls.task, 'classify');
      expect((cls.minConf, cls.window, cls.votes), (0.6, 5, 4));
      expect(cls.byName('thousand')!.denom, 'rs1000');
      expect(cls.byName('five')!.value, 5);
      expect(cls.byName('twenty'), isNull);
      expect(cfg.hasCheck('rs1000'), isTrue);
      expect(cfg.hasCheck('rs500'), isFalse);
    });

    test('an older models.json without a classifier still loads', () {
      final old = ModelsConfig.fromJsonString(jsonEncode({'models': []}));
      expect(old.classifier, isNull);
    });
  });

  group('DenomTracker (4 of the last 5 frames at conf >= 0.6)', () {
    test('a value counts only after enough confident votes', () {
      final t = DenomTracker.of(cls);
      expect(t.add('fifty', 0.9), isNull);
      expect(t.add('fifty', 0.9), isNull);
      expect(t.add('fifty', 0.9), isNull);
      expect(t.add('fifty', 0.9), 'fifty');
    });

    test('low-confidence frames do not vote', () {
      final t = DenomTracker.of(cls);
      for (var i = 0; i < 10; i++) {
        expect(t.add('thousand', 0.4), isNull);
      }
    });

    test('a one-frame flicker does not change the value', () {
      final t = DenomTracker.of(cls);
      for (var i = 0; i < 5; i++) {
        t.add('fifty', 0.9);
      }
      expect(t.add('five', 0.95), 'fifty');
      expect(t.add('fifty', 0.9), 'fifty');
    });

    test('no result (empty frame) counts as no vote', () {
      final t = DenomTracker.of(cls);
      for (var i = 0; i < 4; i++) {
        t.add('fifty', 0.9);
      }
      expect(t.add(null, 0), 'fifty'); // still 4 of 5
      expect(t.add(null, 0), isNull);
    });
  });

  group('sensitivity (phone test 2)', () {
    test('"multiple" and "no note" settle faster: 3 of 5 votes at conf >= 0.45', () {
      final t = DenomTracker.of(cls);
      expect(t.add('multiple', 0.5), isNull);
      expect(t.add('multiple', 0.5), isNull);
      expect(t.add('multiple', 0.5), 'multiple');
    });

    test('a note still needs 4 of 5 votes at conf >= 0.6', () {
      final t = DenomTracker.of(cls);
      for (var i = 0; i < 5; i++) {
        expect(t.add('fifty', 0.5), isNull);
      }
    });

    test('note taken away: unsure frames clear the named note, the same note is named again', () {
      final f = NoteFlow(cfg);
      final events = <FlowEvent?>[];
      for (var i = 0; i < 5; i++) {
        events.add(f.onClassified('fifty', 0.9, at(i * 70)));
      }
      // classifier unsure (no class confident) for clear_after frames, e.g. hand moving the note away
      for (var i = 0; i < cls.clearAfter + cls.window; i++) {
        events.add(f.onClassified('ten', 0.3, at(1000 + i * 70)));
      }
      expect(events.whereType<NoNote>(), hasLength(1));
      for (var i = 0; i < 5; i++) {
        events.add(f.onClassified('fifty', 0.9, at(3000 + i * 70)));
      }
      expect(events.whereType<NamedNote>(), hasLength(2));
    });
  });

  group('scan only when asked (phone test 4)', () {
    NoteFlow flow() => NoteFlow(cfg, scanOnRequest: true);
    List<FlowEvent?> show(NoteFlow f, String name, {int from = 0, int n = 5}) =>
        [for (var i = 0; i < n; i++) f.onClassified(name, 0.9, at(from + i * 70))];

    test('starts idle: camera frames are ignored until Scan', () {
      final f = flow();
      expect(f.mode, FlowMode.idle);
      expect(show(f, 'fifty').whereType<FlowEvent>(), isEmpty);
    });

    test('Scan names one note, then waits again', () {
      final f = flow();
      f.startScan(at(0));
      expect(f.mode, FlowMode.identify);
      expect(show(f, 'fifty', from: 100).whereType<NamedNote>(), hasLength(1));
      expect(f.mode, FlowMode.idle);
      expect(show(f, 'hundred', from: 1000).whereType<FlowEvent>(), isEmpty); // not asked again
    });

    test('Scan the same note twice names it twice', () {
      final f = flow();
      f.startScan(at(0));
      show(f, 'fifty', from: 100);
      f.startScan(at(2000));
      expect(show(f, 'fifty', from: 2100).whereType<NamedNote>(), hasLength(1));
    });

    test('"no note" during a scan is said, and nothing found in time is said too', () {
      final f = flow();
      f.startScan(at(0));
      expect(show(f, 'none', from: 100).whereType<NoNote>(), hasLength(1));
      expect(f.mode, FlowMode.idle);
      f.startScan(at(1000));
      expect(f.onClassified('ten', 0.2, at(1000 + f.scanTimeout.inMilliseconds + 100)), isA<NothingFound>());
      expect(f.mode, FlowMode.idle);
    });

    test('weak but consistent answer: at the scan timeout the most frequent note is named', () {
      final f = flow();
      f.startScan(at(0));
      FlowEvent? last;
      // Rs 5 seen at only 0.45 confidence for the whole scan (phone test 6): never settles normally
      for (var ms = 0; ms <= f.scanTimeout.inMilliseconds + 200; ms += 100) {
        last = f.onClassified('five', 0.45, at(ms)) ?? last;
      }
      expect(last, isA<NamedNote>());
      expect((last as NamedNote).note.name, 'five');
      expect(f.mode, FlowMode.idle);
    });

    test('Rs 1000: Scan names it, Check starts the check from idle, the end of the check goes idle', () {
      final f = flow();
      f.startScan(at(0));
      expect(show(f, 'thousand', from: 100).whereType<NamedNote>().single.checkable, isTrue);
      expect(f.mode, FlowMode.idle);
      expect(f.canCheck, isTrue);
      expect(f.requestCheck(at(1000)), isA<StartCheck>());
      expect(f.mode, FlowMode.check);
      f.newNote();
      expect(f.mode, FlowMode.idle);
      expect(f.canCheck, isFalse);
    });
  });

  group('NoteFlow', () {
    NoteFlow flow() => NoteFlow(cfg);

    void show(NoteFlow f, String name, List<FlowEvent?> out, {int from = 0}) {
      for (var i = 0; i < 5; i++) {
        out.add(f.onClassified(name, 0.9, at(from + i * 70)));
      }
    }

    test('a note that cannot be checked is named once, and the app stays in identify', () {
      final f = flow();
      final events = <FlowEvent?>[];
      show(f, 'fivehundred', events);
      show(f, 'fivehundred', events, from: 400);
      final named = events.whereType<NamedNote>().toList();
      expect(named, hasLength(1));
      expect(named.single.note.label, 'Rs 500');
      expect(named.single.checkable, isFalse);
      expect(f.mode, FlowMode.identify);
    });

    test('models.json can pick the side the check starts on (back = the more reliable model)', () {
      final j = jsonDecode(_json) as Map<String, dynamic>;
      j['start_side'] = {'rs1000': 'back'};
      final f = NoteFlow(ModelsConfig.fromJsonString(jsonEncode(j)));
      final events = <FlowEvent?>[];
      show(f, 'thousand', events);
      expect(f.requestCheck(at(1000))!.side, 'back');
    });

    test('Rs 1000 is only named; the check starts when asked (button or "check")', () {
      final f = flow();
      final events = <FlowEvent?>[];
      show(f, 'thousand', events);
      expect(events.whereType<StartCheck>(), isEmpty);
      final named = events.whereType<NamedNote>().single;
      expect(named.checkable, isTrue); // the app offers "Check"
      expect(f.mode, FlowMode.identify);
      expect(f.canCheck, isTrue);
      final start = f.requestCheck(at(500))!;
      expect(start.denom, 'rs1000');
      expect(start.side, 'front');
      expect(f.mode, FlowMode.check);
      // classifier frames that arrive after the switch are ignored
      expect(f.onClassified('fifty', 0.99, at(1000)), isNull);
    });

    test('asking to check a note we cannot check does nothing', () {
      final f = flow();
      show(f, 'fifty', <FlowEvent?>[]);
      expect(f.canCheck, isFalse);
      expect(f.requestCheck(at(500)), isNull);
      expect(f.mode, FlowMode.identify);
    });

    test('after 10 s with no security feature in view it goes back to identify', () {
      final f = flow();
      show(f, 'thousand', <FlowEvent?>[]);
      f.requestCheck(at(400));
      expect(f.onCheckFrame(2, at(1000)), isNull); // features seen
      expect(f.onCheckFrame(0, at(5000)), isNull);
      expect(f.onCheckFrame(0, at(10900)), isNull); // 9.9 s since last feature
      expect(f.onCheckFrame(0, at(11100)), isA<BackToIdentify>());
      expect(f.mode, FlowMode.identify);
    });

    test('"no note" is never announced as a note; taking the note away lets it be named again', () {
      final f = flow();
      final events = <FlowEvent?>[];
      show(f, 'none', events); // empty table at start: nothing to say
      expect(events.whereType<FlowEvent>(), isEmpty);
      show(f, 'fifty', events, from: 1000);
      show(f, 'none', events, from: 2000);
      show(f, 'fifty', events, from: 3000);
      expect(events.whereType<NamedNote>(), hasLength(2));
      expect(events.whereType<NoNote>(), hasLength(1));
      expect(cfg.classifier!.byName('none')!.none, isTrue);
      expect(cfg.classifier!.byName('fifty')!.none, isFalse);
    });

    test('several notes in view: said once as "multiple notes", no check started', () {
      final f = flow();
      final events = <FlowEvent?>[];
      show(f, 'multiple', events);
      show(f, 'multiple', events, from: 1000);
      expect(events.whereType<MultipleNotes>(), hasLength(1));
      expect(events.whereType<StartCheck>(), isEmpty);
      expect(f.mode, FlowMode.identify);
      show(f, 'thousand', events, from: 2000); // then one Rs 1000 alone: named, checkable
      expect(events.whereType<NamedNote>().single.checkable, isTrue);
      expect(cfg.classifier!.byName('multiple')!.multiple, isTrue);
      expect(cfg.checkedValues, [1000]);
    });

    test('New note goes back to identify, and the same value is named again', () {
      final f = flow();
      final events = <FlowEvent?>[];
      show(f, 'fifty', events);
      f.newNote();
      show(f, 'fifty', events, from: 2000);
      expect(events.whereType<NamedNote>(), hasLength(2));
    });
  });

  group('stream parsing (ultralytics_yolo onStreamingData)', () {
    test('classify payload uses class/name keys', () {
      final r = parseStream({
        'detections': [
          {'class': 3, 'name': 'thousand', 'confidence': 0.87, 'top5': []},
        ],
        'fps': 21.5,
        'processingTimeMs': 31.0,
      });
      expect(r.detections.single.className, 'thousand');
      expect(r.detections.single.confidence, closeTo(0.87, 1e-9));
      expect(r.fps, 21.5);
      expect(r.ms, 31.0);
    });

    test('segment payload uses classIndex/className keys', () {
      final r = parseStream({
        'detections': [
          {'classIndex': 0, 'className': 'watermark_genuine', 'confidence': 0.7},
          {'bad': 1},
        ],
      });
      expect(r.detections.map((d) => d.className), ['watermark_genuine']);
      expect(r.fps, isNull);
    });

    test('top1 picks the most confident result, or null when empty', () {
      expect(parseStream({'detections': []}).top1, isNull);
      final r = parseStream({
        'detections': [
          {'name': 'five', 'confidence': 0.3},
          {'name': 'ten', 'confidence': 0.6},
        ],
      });
      expect(r.top1!.className, 'ten');
    });
  });

  group('phrases', () {
    const five = NoteClass(name: 'five', label: 'Rs 5', value: 5, denom: null);
    const thousand = NoteClass(name: 'thousand', label: 'Rs 1000', value: 1000, denom: 'rs1000');

    test('English', () {
      expect(
        Phrases.note(VoiceLang.en, five, checkable: false, checked: [1000]),
        'This is a 5 rupee note.',
      );
      expect(
        Phrases.note(VoiceLang.en, thousand, checkable: true, checked: [1000]),
        'Checking the front. Lay the note sideways, long edge left to right, filling the frame.',
      );
      expect(
        Phrases.note(VoiceLang.en, thousand, checkable: true, checked: [1000], side: 'back'),
        'Show the back side. Lay the note sideways, long edge left to right, filling the frame.',
      );
      expect(Phrases.showNote(VoiceLang.en), 'Show a note.');
    });

    test('Nepali uses Devanagari digits', () {
      expect(
        Phrases.note(VoiceLang.ne, thousand, checkable: true, checked: [1000]),
        'अगाडिको पाटो जाँच्दै। नोट तेर्सो राखेर फ्रेम भर्नुहोस्।',
      );
      expect(
        Phrases.note(VoiceLang.ne, thousand, checkable: true, checked: [1000], side: 'back'),
        'पछाडिको पाटो देखाउनुहोस्। नोट तेर्सो राखेर फ्रेम भर्नुहोस्।',
      );
      expect(
        Phrases.note(VoiceLang.ne, five, checkable: false, checked: [1000]),
        'यो ५ रुपैयाँको नोट हो।',
      );
    });
  });

  test('shipped models.json: classifier file exists, all 7 notes, only Rs 1000 is checked', () {
    final shipped = ModelsConfig.fromJsonString(
      File('assets/models/models.json').readAsStringSync(),
    );
    final c = shipped.classifier!;
    expect(File(c.file).existsSync(), isTrue, reason: c.file);
    expect(c.task, 'classify');
    final notes = c.classes.where((n) => !n.none && !n.multiple);
    expect(notes.map((n) => n.value).toSet(), {5, 10, 20, 50, 100, 500, 1000});
    expect(c.classes.where((n) => n.none).map((n) => n.name), ['none']); // v2: "no note" class
    expect(c.classes.where((n) => n.multiple).map((n) => n.name), ['multiple']); // v3
    // first-build Rs 1000 check restored on request (21 Dec): original models, front first, shared rule
    expect(shipped.firstSide('rs1000'), 'front');
    expect((shipped.phoneRule.minFeaturesForFake, shipped.phoneRule.minFakeRatio), (2, 0.5));
    for (final m in shipped.models) {
      expect(File(m.file).existsSync(), isTrue, reason: m.file);
    }
    expect(shipped.checkedValues, [1000]);
    expect(shipped.hasCheck(c.byName('thousand')!.denom!), isTrue);
  });
}
