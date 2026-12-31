// Spotlight baseline (MM-06): run each query line from stdin through Spotlight, limited to one folder.
//
//   swift evaluation/spotlight_check.swift --scope <folder> [--k 10] [--mode words|phrase] [--timeout 20] < queries.txt
//
// Prints one JSON line per input line, in input order:
//   {"query": "...", "results": ["/abs/path", ...], "ms": 41.2, "found": 57, "timed_out": false, "form": "any"}
// "results" is best first, at most k, plain folders left out. "found" counts every match before the cut.
// Written on Linux without a Swift compiler: untested until it runs on a Mac. evaluation/spotlight_check.py drives it.

import Foundation

struct Options {
    var scope = ""
    var k = 10
    var mode = "words"
    var timeout = 20.0
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write("spotlight_check: \(message)\n".data(using: .utf8)!)
    exit(2)
}

func parseOptions() -> Options {
    var o = Options()
    var args = Array(CommandLine.arguments.dropFirst())
    while !args.isEmpty {
        let flag = args.removeFirst()
        guard !args.isEmpty else { fail("missing value for \(flag)") }
        let value = args.removeFirst()
        switch flag {
        case "--scope": o.scope = value
        case "--k": o.k = Int(value) ?? o.k
        case "--mode": o.mode = value
        case "--timeout": o.timeout = Double(value) ?? o.timeout
        default: fail("unknown option \(flag)")
        }
    }
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: o.scope, isDirectory: &isDir), isDir.boolValue else {
        fail("--scope must be an existing folder")
    }
    guard o.mode == "words" || o.mode == "phrase" else { fail("--mode must be words or phrase") }
    return o
}

// Inside a quoted Spotlight value, \ and " must be escaped, and * and ? are wildcards unless escaped.
func escape(_ s: String) -> String {
    var out = ""
    for ch in s {
        if "\\\"*?".contains(ch) { out.append("\\") }
        out.append(ch)
    }
    return out
}

// Free text as the Spotlight search bar treats it (approximation): every word must match (AND), each as a word
// prefix ("word*"), ignoring case (c), diacritics (d), matching at word starts (w).
// "**" means "any text attribute, file contents included" (the form Finder saved searches use). If this macOS
// will not parse it, fall back to contents OR display name, which is what the search bar mostly matches.
func predicate(for query: String, mode: String) -> (NSPredicate, String)? {
    let terms: [String] = mode == "phrase"
        ? [query.trimmingCharacters(in: .whitespacesAndNewlines)]
        : query.split(whereSeparator: { $0.isWhitespace })
            .map { $0.trimmingCharacters(in: CharacterSet.alphanumerics.inverted) }
    let values = terms.filter { !$0.isEmpty }.map { "\"\(escape($0))*\"cdw" }
    guard !values.isEmpty else { return nil }
    let any = values.map { "(** == \($0))" }.joined(separator: " && ")
    if let p = NSPredicate(fromMetadataQueryString: any) { return (p, "any") }
    let explicit = values.map { "(kMDItemTextContent == \($0) || kMDItemDisplayName == \($0))" }
        .joined(separator: " && ")
    if let p = NSPredicate(fromMetadataQueryString: explicit) { return (p, "explicit") }
    return nil
}

// NSMetadataQuery posts its notifications on the run loop of the thread that started it (here the main thread),
// so the caller must keep running the main run loop until "finished gathering" arrives.
final class Waiter: NSObject {
    var done = false
    @objc func finished(_ note: Notification) { done = true }
}

func run(_ predicate: NSPredicate, scope: URL, k: Int, timeout: Double) -> (paths: [String], found: Int, ms: Double, timedOut: Bool) {
    let query = NSMetadataQuery()
    query.predicate = predicate
    query.searchScopes = [scope]
    let waiter = Waiter()
    NotificationCenter.default.addObserver(waiter, selector: #selector(Waiter.finished(_:)),
                                           name: .NSMetadataQueryDidFinishGathering, object: query)
    defer { NotificationCenter.default.removeObserver(waiter) }
    let start = Date()
    guard query.start() else { fail("NSMetadataQuery would not start (is Spotlight indexing on for this disk?)") }
    let deadline = start.addingTimeInterval(timeout)
    while !waiter.done && Date() < deadline {
        // run(mode:before:) returns as soon as one event is handled, or at once if nothing is attached.
        if !RunLoop.main.run(mode: .default, before: min(deadline, Date().addingTimeInterval(0.05))) {
            Thread.sleep(forTimeInterval: 0.01)
        }
    }
    let ms = Date().timeIntervalSince(start) * 1000
    query.disableUpdates()  // freeze the result list while reading it
    query.stop()

    var rows: [(path: String, relevance: Double?, order: Int)] = []
    for i in 0..<query.resultCount {
        guard let item = query.result(at: i) as? NSMetadataItem,
              let path = item.value(forAttribute: NSMetadataItemPathKey) as? String else { continue }
        // Plain folders match by name; ReFinder only ranks files. Packages (.key, .pages) are kept.
        if (item.value(forAttribute: NSMetadataItemContentTypeKey) as? String) == "public.folder" { continue }
        // Relevance exists only when the match involved file contents; otherwise it is nil.
        let relevance = query.value(ofAttribute: NSMetadataQueryResultContentRelevanceAttribute, forResultAt: i) as? Double
        rows.append((path, relevance, i))
    }
    // Best relevance first; items without relevance after, in the order Spotlight gathered them.
    rows.sort { a, b in
        let ra = a.relevance ?? -1, rb = b.relevance ?? -1
        return ra != rb ? ra > rb : a.order < b.order
    }
    return (rows.prefix(k).map { $0.path }, rows.count, ms, !waiter.done)
}

func emit(_ object: [String: Any]) {
    guard var data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) else {
        fail("could not encode a result as JSON")
    }
    data.append(0x0A)
    FileHandle.standardOutput.write(data)
}

let options = parseOptions()
let scope = URL(fileURLWithPath: options.scope).standardizedFileURL
while let line = readLine(strippingNewline: true) {
    guard let built = predicate(for: line, mode: options.mode) else {
        // Blank or punctuation-only line: still one output line, so outputs stay aligned with inputs.
        emit(["query": line, "results": [String](), "ms": 0, "found": 0, "timed_out": false, "form": "none"])
        continue
    }
    let (pred, form) = built
    let r = run(pred, scope: scope, k: options.k, timeout: options.timeout)
    emit(["query": line, "results": r.paths, "ms": (r.ms * 10).rounded() / 10, "found": r.found,
          "timed_out": r.timedOut, "form": form])
}
