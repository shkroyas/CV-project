import 'package:flutter_test/flutter_test.dart';
import 'package:notecheck/commands.dart';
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
}
