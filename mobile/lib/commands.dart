// Spoken commands (ours, not in the paper). The phone's own speech recogniser (speech_to_text) turns speech
// into text; this file only decides which command the text is. Plain keyword matching, no AI, unit-tested.

enum Command { newNote, front, back, repeat, nepali, english, voiceOff, voiceOn, check, scan }

/// Keywords per command, English and Nepali (Devanagari, as Google's recogniser writes it).
/// Order matters: more specific phrases first, so "voice off" is never read as something shorter.
const _keywords = <(Command, List<String>)>[
  (Command.voiceOff, ['voice off', 'mute', 'आवाज बन्द', 'चुप']),
  (Command.voiceOn, ['voice on', 'unmute', 'आवाज खोल', 'आवाज खुला']),
  (Command.newNote, ['new note', 'next note', 'another note', 'नयाँ नोट', 'अर्को नोट']),
  (
    Command.scan,
    ['scan', 'search', 'start', 'find', 'what', 'which', 'खोज', 'सुरु', 'स्क्यान', 'कुन', 'के हो'],
  ),
  (Command.check, ['check', 'genuine', 'जाँच', 'असली']),
  (Command.repeat, ['repeat', 'say again', 'again', 'फेरि भन', 'फेरि']),
  (Command.nepali, ['nepali', 'नेपाली']),
  (Command.english, ['english', 'अंग्रेजी', 'अङ्ग्रेजी', 'इंग्लिस', 'इङ्ग्लिस']),
  (Command.front, ['front', 'अगाडि']),
  (Command.back, ['back', 'पछाडि']),
];

Command? parseCommand(String heard) {
  final t = heard.toLowerCase().trim();
  if (t.isEmpty) return null;
  for (final (cmd, words) in _keywords) {
    for (final w in words) {
      if (t.contains(w)) return cmd;
    }
  }
  return null;
}

/// Locale for the recogniser: listen in the language the app speaks.
String speechLocale({required bool nepali}) => nepali ? 'ne_NP' : 'en_US';

/// The recogniser returns several guesses; the first one that is a command wins.
Command? firstCommand(Iterable<String> alternates) {
  for (final a in alternates) {
    final c = parseCommand(a);
    if (c != null) return c;
  }
  return null;
}
