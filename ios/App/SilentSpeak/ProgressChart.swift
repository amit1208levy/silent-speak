import Charts
import LipKit
import SwiftUI

/// How each version of the model did, so the person can see whether training
/// really helps. The first measure is the person's own: in the test tab they
/// say whatever they choose and mark each reading right or wrong. The others
/// are measured automatically on the test sentences (which the model never
/// trains on): every version whose model is kept is scored on the same,
/// current test recordings; older ones keep the score they had, and are marked.
struct ProgressChart: View {
    @EnvironmentObject var coach: Coach
    @State private var measure = Measure.judged

    enum Measure: String, CaseIterable, Identifiable {
        case judged = "הסימון שלך", free = "שגיאות בתמלול חופשי", sentence = "משפט נכון מהרשימה",
             words = "שגיאות מילים (בלי מילון)", letters = "שגיאות אותיות או צלילים"
        var id: Self { self }
        var higherIsBetter: Bool { self == .judged || self == .sentence }
        func value(_ e: Evaluation) -> Double? {
            switch self {
            case .judged: return nil
            case .free: return e.freeWER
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
        if measure == .judged {
            return Dictionary(grouping: coach.judgments.filter { $0.model == nil }, by: \.version)
                .map { v, js in
                    Point(version: v, value: Double(js.filter(\.right).count) / Double(js.count) * 100,
                          n: js.count, current: true)
                }
                .sorted { $0.version < $1.version }
        }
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
            // Five measures do not fit side by side on a phone.
            .pickerStyle(.menu)

            if measure == .judged, points.isEmpty {
                Text("בלשונית מבחן תגיד מה שאתה רוצה ותסמן אם המודל צדק או טעה. כאן תראה כמה פעמים כל גרסה צדקה.")
                    .font(.footnote).foregroundStyle(.secondary)
            } else if measure != .judged, points.count < 2 {
                Text(coach.testEntries.isEmpty
                     ? "אין הקלטות של משפטי מבחן, אז אין מדידה אוטומטית. הסימון שלך בלשונית מבחן הוא המדד."
                     : "הגרף יופיע אחרי שתי גרסאות עם ציון מבחן.")
                    .font(.footnote).foregroundStyle(.secondary)
            } else {
                Chart(points) { p in
                    LineMark(x: .value("גרסה", p.version), y: .value(measure.rawValue, p.value))
                        .foregroundStyle(.blue)
                    PointMark(x: .value("גרסה", p.version), y: .value(measure.rawValue, p.value))
                        .foregroundStyle(p.current ? .blue : .gray)
                        .annotation(position: .top, spacing: 4) {
                            Text(measure == .judged ? "\(Int(p.value.rounded()))% · \(p.n)" : "\(Int(p.value.rounded()))%")
                                .font(.caption2).foregroundStyle(.secondary)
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
                if measure == .judged {
                    Text("כל נקודה: כמה פעמים סימנת שהגרסה צדקה, ומתוך כמה סימונים. עם 20 סימונים ומעלה לגרסה המספר אמין יותר.")
                        .font(.footnote).foregroundStyle(.secondary)
                } else if points.contains(where: { !$0.current }) {
                    Text("נקודה אפורה: גרסה ישנה שנמדדה על פחות הקלטות מבחן, כי המודל שלה לא נשמר.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                if measure != .judged, coach.testEntries.count < 20 {
                    Text("יש \(coach.testEntries.count) הקלטות מבחן: עם 20 ומעלה הגרף אמין יותר.")
                        .font(.footnote).foregroundStyle(.orange)
                }
            }
            if measure != .judged, coach.rescoring {
                ProgressView("בודק את כל הגרסאות על הקלטות המבחן…").font(.footnote)
            }
        }
        .padding(.vertical, 4)
        .onAppear { coach.rescoreAll() }
    }
}
