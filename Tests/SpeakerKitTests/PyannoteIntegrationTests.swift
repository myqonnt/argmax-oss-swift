//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import WhisperKit
@testable import SpeakerKit

// Set SPEAKERKIT_MODEL_FOLDER to run the model tests offline with bundled models.
func makeSpeakerKit(segmenterWorkers: Int = 1, embedderWorkers: Int? = nil) async throws -> SpeakerKit {
    let folder = ProcessInfo.processInfo.environment["SPEAKERKIT_MODEL_FOLDER"]
    return try await SpeakerKit(PyannoteConfig(
        modelFolder: folder,
        download: folder == nil,
        concurrentSegmenterWorkers: segmenterWorkers,
        concurrentEmbedderWorkers: embedderWorkers
    ))
}

final class PyannoteIntegrationTests: XCTestCase {

    private func loadAudio(named name: String, extension ext: String = "wav") throws -> [Float] {
        guard let url = Bundle.module.url(forResource: name, withExtension: ext) else {
            throw XCTSkip("Audio file \(name).\(ext) not found in test bundle")
        }
        let audioBuffer = try AudioProcessor.loadAudio(fromPath: url.path)
        return AudioProcessor.convertBufferToArray(buffer: audioBuffer)
    }

    func testDiarizationWithCustomClusteringOptions() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await makeSpeakerKit()
        let defaultResult = try await speakerKit.diarize(audioArray: audioArray)
        XCTAssertGreaterThan(defaultResult.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(defaultResult.segments.isEmpty, "Should have at least one segment")

        let resultWithLowerThreshold = try await speakerKit.diarize(audioArray: audioArray, options: PyannoteDiarizationOptions(
            clusterDistanceThreshold: 0.2,
            minClusterSize: 1
        ))
        XCTAssertGreaterThanOrEqual(resultWithLowerThreshold.speakerCount, defaultResult.speakerCount,
                                    "Lower threshold should result in equal or more speakers")
    }

    func testDiarizationOptionsWithMinActiveOffset() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await makeSpeakerKit()
        let result = try await speakerKit.diarize(audioArray: audioArray, options: PyannoteDiarizationOptions(
            numberOfSpeakers: nil,
            minActiveOffset: 0.5,
            clusterDistanceThreshold: 0.3,
            minClusterSize: 1,
            useExclusiveReconciliation: false
        ))

        XCTAssertGreaterThan(result.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(result.segments.isEmpty, "Should have at least one segment")
    }

    func testDiarizationBasicSanity() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await makeSpeakerKit()
        let result = try await speakerKit.diarize(audioArray: audioArray)
        XCTAssertGreaterThan(result.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(result.segments.isEmpty, "Should have at least one segment")
    }

    func testDiarizationReportsEmbeddingProgressBeforeClustering() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await makeSpeakerKit()
        let (progress, continuation) = AsyncStream.makeStream(of: Int64.self)
        _ = try await speakerKit.diarize(audioArray: audioArray) { continuation.yield($0.completedUnitCount) }
        continuation.finish()

        var values: [Int64] = []
        for await value in progress { values.append(value) }
        XCTAssertTrue(values.contains { $0 > 0 && $0 < 85 },
                      "Segmentation + embedding progress (0-85) should reach the caller before clustering, got \(values)")
        XCTAssertTrue(zip(values, values.dropFirst()).allSatisfy { $0 < $1 }, "Progress should only move forward, got \(values)")
        XCTAssertEqual(values.last, 100, "Progress should end at 100, got \(values)")
    }

    func testDiarizationStopsWhenCancelledDuringEmbedding() async throws {
        try await checkCancellation(useAudioSource: false)
    }

    func testAudioSourceStopsWhenCancelledDuringEmbedding() async throws {
        try await checkCancellation(useAudioSource: true)
    }

    private func checkCancellation(useAudioSource: Bool) async throws {
        // Repeat the clip so the segmenter yields many chunks, leaving embedding work to skip after the cancel.
        let clip = try loadAudio(named: "VADAudio")
        let audioArray = Array(repeating: clip, count: 20).flatMap { $0 }
        let speakerKit = try await makeSpeakerKit(segmenterWorkers: 2, embedderWorkers: useAudioSource ? 2 : 1)
        let (progress, continuation) = AsyncStream.makeStream(of: Int64.self)
        let diarization = Task {
            defer { continuation.finish() }
            if useAudioSource {
                let source = ArraySpeakerDiarizationAudioSource(samples: audioArray, sampleRate: 16_000)
                return try await speakerKit.diarize(audioSource: source) { continuation.yield($0.completedUnitCount) }
            }
            return try await speakerKit.diarize(audioArray: audioArray) { continuation.yield($0.completedUnitCount) }
        }

        // The stream buffers early values, so cancelling from here once a value arrives has no race with Task creation.
        var values: [Int64] = []
        for await value in progress {
            values.append(value)
            if value > 0 { diarization.cancel() }
        }

        do {
            _ = try await diarization.value
            XCTFail("A cancelled diarization should throw instead of returning a result, got \(values)")
        } catch is CancellationError {}
        XCTAssertTrue(values.contains { $0 > 0 })
        XCTAssertLessThan(values.max() ?? 0, 84, "Embedding should stop soon after the cancel, got \(values)")

        if useAudioSource {
            let source = ArraySpeakerDiarizationAudioSource(samples: clip, sampleRate: 16_000)
            let retry = try await speakerKit.diarize(audioSource: source)
            XCTAssertFalse(retry.segments.isEmpty)
            XCTAssertTrue(retry.speakers.contains { $0.voiceprint != nil })
        }
    }
}
