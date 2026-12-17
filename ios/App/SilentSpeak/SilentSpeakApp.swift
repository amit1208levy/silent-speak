import SwiftUI

@main
struct SilentSpeakApp: App {
    var body: some Scene {
        WindowGroup {
            NavigationStack {
                SelfTestView()
            }
            .environment(\.layoutDirection, .rightToLeft)
            .environment(\.locale, Locale(identifier: "he"))
        }
    }
}
