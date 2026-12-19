import Charts
import LipKit
import SwiftUI

/// How each version of the model did on the test sentences (which it never
/// trains on), so the person can see whether training really helps. Every
/// version whose model is kept is scored on the same, current test
/// recordings; older ones keep the score they had, and are marked.
struct ProgressChart: View {
    @EnvironmentObject var coach: Coach
    @State private var measure = Measure.sentence

    enum Measure: String, CaseIterable, Identifiable {
        case sentence = "משפט נכון", words = "שגיאות מילים", letters = "שגיאות אותיות"
        var id: Self { self }
        var higherIsBetter: Bool { self == .sentence }
        func value(_ e: Evaluation) -> Double? {
            switch self {
            case .sentence: return e.sentenceAccuracy
            case .words: return e.wer
            case .letters: return e.cer
            }
        }
    }

    struct Point: Identifiable {
        let version: Int
        let value: Double
        let n: Int
        let current: Bool   // measured on all of today's test recordings
        var id: Int { version }
    }

    /// One point per version (a training that kept the old model repeats it).
    var points: [Point] {
        let set = Coach.testSet(coach.testEntries)
        var byVersion: [Int: Point] = [:]
        for m in coach.metrics {
            guard let t = m.test, let v = measure.value(t) else { continue }
            byVersion[m.version] = Point(version: m.version, value: v * 100, n: t.n, current: m.testSet == set)
        }
        return byVersion.values.sorted { $0.version < $1.version }
    }

    var body: some View {
        let points = points
        VStack(alignment: .leading, spacing: 8) {
            Picker("מדד", selection: $measure) {
                ForEach(Measure.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)

            if points.count < 2 {
                Text(coach.testEntries.isEmpty
                     ? "הקלט כמה משפטים בלשונית מבחן: הגרף מראה איך כל גרסה מצליחה בהם."
                     : "הגרף יופיע אחרי שתי גרסאות עם ציון מבחן.")
                    .font(.footnote).foregroundStyle(.secondary)
            } else {
                Chart(points) { p in
                    LineMark(x: .value("גרסה", p.version), y: .value(measure.rawValue, p.value))
                        .foregroundStyle(.blue)
                    PointMark(x: .value("גרסה", p.version), y: .value(measure.rawValue, p.value))
                        .foregroundStyle(p.current ? .blue : .gray)
                        .annotation(position: .top, spacing: 4) {
                            Text("\(Int(p.value.rounded()))%").font(.caption2).foregroundStyle(.secondary)
                        }
                }
                .chartXAxis {
                    AxisMarks(values: points.map(\.version)) { v in
                        AxisGridLine()
                        AxisValueLabel { if let i = v.as(Int.self) { Text("\(i)") } }
                    }
                }
                .chartYAxis {
                    AxisMarks(values: [0, 25, 50, 75, 100]) { v in
                        AxisGridLine()
                        AxisValueLabel { if let i = v.as(Int.self) { Text("\(i)%") } }
                    }
                }
                .chartYScale(domain: 0...max(100, (points.map(\.value).max() ?? 0).rounded(.up)))
                .chartXAxisLabel("גרסה", alignment: .center)
                // Versions read left to right, as on any chart.
                .environment(\.layoutDirection, .leftToRight)
                .frame(height: 200)

                Text(measure.higherIsBetter ? "למעלה זה טוב." : "למטה זה טוב.")
                    .font(.footnote).foregroundStyle(.secondary)
                if points.contains(where: { !$0.current }) {
                    Text("נקודה אפורה: גרסה ישנה שנמדדה על פחות הקלטות מבחן, כי המודל שלה לא נשמר.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                if coach.testEntries.count < 20 {
                    Text("יש \(coach.testEntries.count) הקלטות מבחן: עם 20 ומעלה הגרף אמין יותר.")
                        .font(.footnote).foregroundStyle(.orange)
                }
            }
            if coach.rescoring {
                ProgressView("בודק את כל הגרסאות על הקלטות המבחן…").font(.footnote)
            }
        }
        .padding(.vertical, 4)
        .onAppear { coach.rescoreAll() }
    }
}
