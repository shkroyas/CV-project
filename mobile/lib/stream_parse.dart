// Parses ultralytics_yolo `onStreamingData` events.
// Why not `onResult`: in plugin 0.8.2 a classify model's result never reaches onResult. Android sends
// it as {class, name, confidence}, but the Dart parser only keeps maps with classIndex/className.
// Detect/segment results use classIndex/className. This accepts both.

import 'verdict.dart';

class StreamFrame {
  final List<Detection> detections;
  final double? fps;
  final double? ms;

  const StreamFrame(this.detections, this.fps, this.ms);

  /// Most confident result (the classifier's top-1), or null for an empty frame.
  Detection? get top1 {
    Detection? best;
    for (final d in detections) {
      if (best == null || d.confidence > best.confidence) best = d;
    }
    return best;
  }
}

StreamFrame parseStream(Map<dynamic, dynamic> event) {
  final out = <Detection>[];
  for (final d in event['detections'] as List? ?? const []) {
    if (d is! Map) continue;
    final name = d['className'] ?? d['name'];
    final conf = d['confidence'];
    if (name is String && conf is num) out.add(Detection(name, conf.toDouble()));
  }
  double? num_(Object? v) => v is num ? v.toDouble() : null;
  return StreamFrame(out, num_(event['fps']), num_(event['processingTimeMs']));
}
