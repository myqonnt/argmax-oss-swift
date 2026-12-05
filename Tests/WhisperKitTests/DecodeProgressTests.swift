//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import CoreML
import os.lock
@testable import WhisperKit
import XCTest

final class DecodeProgressTests: XCTestCase {
    func testProgressIsOnlyDecodedWhenRequestedAndPreservesFinalFallback() async throws {
        let previousLogLevel = Logging.shared.logLevel
        Logging.updateLogLevel(.none)
        defer { Logging.updateLogLevel(previousLogLevel) }

        let noCallback = try await MockTextDecoder.makePromptDecodingContext(sampleLength: 40)
        let tokenizer = CountingTokenizer(specialTokenBegin: 1000)
        noCallback.decoder.tokenizer = tokenizer
        noCallback.decoder.script = [.init(token: 100, confident: true)]
        var options = noCallback.options
        options.language = "en"

        let baseline = try await noCallback.decoder.decodeText(
            from: noCallback.encoderOutput, using: noCallback.inputs, sampler: noCallback.sampler, options: options
        )
        XCTAssertEqual(tokenizer.decodedSequences, [baseline.tokens], "Only decode the final transcript without a progress callback")
        XCTAssertEqual(noCallback.decoder.predictionCount, noCallback.inputs.initialPrompt.count - 1 + options.sampleLength)
        XCTAssertEqual(baseline.fallback?.fallbackReason, "compressionRatioThreshold")
        XCTAssertEqual(baseline.fallback?.needsFallback, true)

        let withCallback = try await MockTextDecoder.makePromptDecodingContext(sampleLength: 40)
        withCallback.decoder.script = noCallback.decoder.script
        let received = OSAllocatedUnfairLock(initialState: Optional<TranscriptionProgress>.none)
        let progressReceived = XCTestExpectation(description: "Progress with a sampled token")
        let result = try await withCallback.decoder.decodeText(
            from: withCallback.encoderOutput, using: withCallback.inputs, sampler: withCallback.sampler, options: options
        ) { progress in
            if progress.tokens.contains(100) {
                received.withLock {
                    if $0 == nil {
                        $0 = progress
                        progressReceived.fulfill()
                    }
                }
            }
            return nil
        }
        await fulfillment(of: [progressReceived], timeout: 2)
        let progress = try XCTUnwrap(received.withLock { $0 })
        XCTAssertEqual(progress.text, "mock text")
        XCTAssertNotNil(progress.avgLogprob)
        XCTAssertEqual(progress.compressionRatio, TextUtilities.compressionRatio(of: progress.tokens))
        XCTAssertEqual(result.tokens, baseline.tokens)
        XCTAssertEqual(result.text, baseline.text)
        XCTAssertEqual(result.compressionRatio, baseline.compressionRatio)
        XCTAssertEqual(result.fallback?.fallbackReason, baseline.fallback?.fallbackReason)
    }

    func testProgressCallbackCanStopDecodingEarly() async throws {
        let context = try await MockTextDecoder.makePromptDecodingContext(sampleLength: 40)
        context.decoder.script = [.init(token: 100, confident: true)]
        let result = try await context.decoder.decodeText(
            from: context.encoderOutput, using: context.inputs,
            sampler: YieldingSampler(wrapped: context.sampler), options: context.options
        ) { progress in
            progress.tokens.contains(100) ? false : nil
        }

        XCTAssertTrue(result.tokens.contains(100))
        XCTAssertLessThan(context.decoder.predictionCount, context.inputs.initialPrompt.count - 1 + context.options.sampleLength)
    }

    func testBatchOnlyForwardsSubscribedCallbacks() async throws {
        let kit = try await BatchProgressProbe(WhisperKitConfig(verbose: false, load: false, download: false))
        _ = await kit.transcribeWithResults(audioArrays: [[0], [1]])
        XCTAssertEqual(kit.callbacks.withLock { $0 }, [false, false])

        let ids = OSAllocatedUnfairLock(initialState: Set<Int>())
        _ = await kit.transcribeWithResults(audioArrays: [[0], [1]]) { progress in
            _ = ids.withLock { $0.insert(progress.windowId) }
            return false
        }
        XCTAssertEqual(kit.callbacks.withLock { $0 }, [false, false, true, true])
        XCTAssertEqual(ids.withLock { $0 }, Set([0, 1]))
        XCTAssertEqual(kit.stopRequests.withLock { $0 }, 2)
    }

    private struct YieldingSampler: TokenSampling {
        let wrapped: GreedyTokenSampler

        func update(tokens: [Int], logits: MLMultiArray, logProbs: [Float]) async -> SamplingResult {
            if tokens.contains(100) {
                // Give the detached callback a chance to set the stop flag during mock inference.
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            return await wrapped.update(tokens: tokens, logits: logits, logProbs: logProbs)
        }

        func finalize(tokens: [Int], logProbs: [Float]) -> SamplingResult {
            wrapped.finalize(tokens: tokens, logProbs: logProbs)
        }
    }

    private final class CountingTokenizer: CustomTokenizer {
        private(set) var decodedSequences: [[Int]] = []

        override func decode(tokens: [Int]) -> String {
            decodedSequences.append(tokens)
            return super.decode(tokens: tokens)
        }
    }

    private final class BatchProgressProbe: WhisperKit {
        let callbacks = OSAllocatedUnfairLock(initialState: [Bool]())
        let stopRequests = OSAllocatedUnfairLock(initialState: 0)

        override func transcribe(
            audioArray: [Float],
            decodeOptions: DecodingOptions? = nil,
            callback: TranscriptionCallback? = nil,
            segmentCallback: SegmentDiscoveryCallback? = nil
        ) async throws -> [TranscriptionResult] {
            callbacks.withLock { $0.append(callback != nil) }
            if callback?(TranscriptionProgress(timings: TranscriptionTimings(), text: "mock text", tokens: [100])) == false {
                stopRequests.withLock { $0 += 1 }
            }
            return []
        }
    }
}
