import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/commands.dart';
import 'package:notecheck/models_config.dart';
import 'package:notecheck/voice.dart';

void main() {
  test('English commands, any case, extra words around them', () {
    expect(parseCommand('New note'), Command.newNote);
    expect(parseCommand('please check a new note'), Command.newNote);
    expect(parseCommand('FRONT'), Command.front);
    expect(parseCommand('front side'), Command.front);
    expect(parseCommand('back side please'), Command.back);
    expect(parseCommand('repeat'), Command.repeat);
    expect(parseCommand('say again'), Command.repeat);
    expect(parseCommand('Nepali'), Command.nepali);
    expect(parseCommand('English'), Command.english);
    expect(parseCommand('voice off'), Command.voiceOff);
    expect(parseCommand('voice on'), Command.voiceOn);
    expect(parseCommand('check'), Command.check);
    expect(parseCommand('scan'), Command.scan);
    expect(parseCommand('what is this note'), Command.scan);
    expect(parseCommand('which note is this'), Command.scan);
    expect(parseCommand('start scanning'), Command.scan);
    expect(parseCommand('search'), Command.scan);
    expect(parseCommand('check the note'), Command.check);
    expect(parseCommand('is it genuine'), Command.check);
  });

  test('Nepali commands (Devanagari, as Google returns them)', () {
    expect(parseCommand('नयाँ नोट'), Command.newNote);
    expect(parseCommand('अर्को नोट'), Command.newNote);
    expect(parseCommand('अगाडि'), Command.front);
    expect(parseCommand('अगाडिको पाटो'), Command.front);
    expect(parseCommand('पछाडि'), Command.back);
    expect(parseCommand('फेरि भन'), Command.repeat);
    expect(parseCommand('नेपाली'), Command.nepali);
    expect(parseCommand('अंग्रेजी'), Command.english);
    expect(parseCommand('अङ्ग्रेजी'), Command.english);
    expect(parseCommand('आवाज बन्द'), Command.voiceOff);
    expect(parseCommand('आवाज खोल'), Command.voiceOn);
    expect(parseCommand('जाँच'), Command.check);
    expect(parseCommand('खोज'), Command.scan);
    expect(parseCommand('यो कुन नोट हो'), Command.scan);
    expect(parseCommand('यो के हो'), Command.scan);
    expect(parseCommand('सुरु गर'), Command.scan);
    expect(parseCommand('जाँच गर'), Command.check);
    expect(parseCommand('असली हो'), Command.check);
  });

  test('unknown or empty speech is no command', () {
    expect(parseCommand(''), isNull);
    expect(parseCommand('hello there'), isNull);
    expect(parseCommand('नमस्ते'), isNull);
  });

  test('"voice off" is not read as "back" or anything else', () {
    // checked in order: the longer, more specific phrases win
    expect(parseCommand('turn the voice off'), Command.voiceOff);
    expect(parseCommand('go back'), Command.back);
  });

  test('speech locale follows the voice language', () {
    expect(speechLocale(nepali: true), 'ne_NP');
    expect(speechLocale(nepali: false), 'en_US');
  });

  test('phrases for voice commands', () {
    expect(Phrases.notUnderstood(VoiceLang.en), 'Sorry, say that again.');
    expect(Phrases.notUnderstood(VoiceLang.ne), 'माफ गर्नुहोस्, फेरि भन्नुहोस्।');
    expect(Phrases.noSide(VoiceLang.en, [1000]), 'Show a 1000 rupee note first.');
  });

  test('first alternate that is a command wins', () {
    expect(firstCommand(['hello', 'new note', 'back']), Command.newNote);
    expect(firstCommand(['hello']), isNull);
    expect(firstCommand([]), isNull);
  });

  test('multiple notes phrase', () {
    expect(Phrases.multiple(VoiceLang.en), 'Multiple notes. Show one note at a time.');
    expect(Phrases.multiple(VoiceLang.ne), 'धेरै नोट। एक पटकमा एउटा नोट देखाउनुहोस्।');
  });

  test('Rs 1000 named: the app offers the check', () {
    const n = NoteClass(name: 'thousand', label: 'Rs 1000', value: 1000, denom: 'rs1000');
    expect(Phrases.offerCheck(VoiceLang.en, n), 'This is a 1000 rupee note. To check it, say check, or tap Check.');
    expect(Phrases.offerCheck(VoiceLang.ne, n), 'यो १००० रुपैयाँको नोट हो। जाँच्न "जाँच" भन्नुहोस् वा Check थिच्नुहोस्।');
  });

  test('scan phrases', () {
    expect(Phrases.askScan(VoiceLang.en), 'Say scan, or tap Scan, to find a note.');
    expect(Phrases.nothingFound(VoiceLang.en), 'No note found.');
    expect(Phrases.nothingFound(VoiceLang.ne), 'कुनै नोट भेटिएन।');
  });
}
