import CRapidSpeech
import Foundation

enum JevError: Error {
    case native(String)
    case usage

    init(_ info: rs_error_info_t) {
        var message = info.message
        self = .native(withUnsafeBytes(of: &message) {
            String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
        })
    }
}

func json(_ result: UnsafeMutablePointer<CChar>?, error: rs_error_info_t) throws -> String {
    guard let result else { throw JevError(error) }
    defer { rs_jev_json_free(result) }
    return String(cString: result)
}

func run() throws {
    guard CommandLine.arguments.count == 3 else { throw JevError.usage }
    let modelPath = CommandLine.arguments[1]
    let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]))
    guard data.count.isMultiple(of: 2) else { throw JevError.usage }
    let bytes = Array(data)
    let samples = stride(from: 0, to: bytes.count, by: 2).map { index -> Float in
        let word = UInt16(bytes[index]) | (UInt16(bytes[index + 1]) << 8)
        return Float(Int16(bitPattern: word)) / 32768
    }

    var error = rs_error_info_t()
    guard let model = rs_jev_model_load(modelPath, 4, true, &error) else { throw JevError(error) }
    defer { rs_jev_model_free(model) }

    let choice = #"{"task":"choice","question":"What language is spoken?","criteria":["Mandarin Chinese","English","Japanese"]}"#
    let answer = samples.withUnsafeBufferPointer { audio in
        var clip = rs_jev_audio_t(samples: audio.baseAddress, count: audio.count)
        return rs_jev_classify(model, choice, &clip, 1, &error)
    }
    print(try json(answer, error: error))

    let vad = #"{"task":"noul","question":"Is human speech active now?","pad_final_chunk":true}"#
    guard let stream = rs_jev_stream_start(model, vad, &error) else { throw JevError(error) }
    defer { rs_jev_stream_free(stream) }
    for start in stride(from: 0, to: samples.count, by: Int(RS_JEV_CHUNK_SAMPLES)) {
        let end = min(start + Int(RS_JEV_CHUNK_SAMPLES), samples.count)
        let events = samples[start..<end].withUnsafeBufferPointer { audio in
            rs_jev_stream_push(stream, audio.baseAddress, audio.count, &error)
        }
        print(try json(events, error: error))
    }
    print(try json(rs_jev_stream_finish(stream, &error), error: error))
}

try run()
