//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
@testable import SpeakerKit

final class SpeakerDiarizationAudioSourceTests: XCTestCase {
    func testArrayAudioSourceClampsAndReadsRanges() throws {
        let samples = (0..<16).map(Float.init)
        let source = ArraySpeakerDiarizationAudioSource(samples: samples, sampleRate: 16_000)

        XCTAssertEqual(source.sampleRate, 16_000)
        XCTAssertEqual(source.sampleCount, samples.count)
        XCTAssertEqual(try source.readSamples(startSample: 4, endSample: 9), Array(samples[4..<9]))
        XCTAssertEqual(try source.readSamples(startSample: -4, endSample: 4), Array(samples[0..<4]))
        XCTAssertEqual(try source.readSamples(startSample: 8, endSample: 8), [])
    }
}

final class SpeakerSegmenterOutputQueueTests: XCTestCase {
    private func waitForWorkers(_ queue: SpeakerSegmenterOutputQueue<Int>, count: Int) async {
        let deadline = Date().addingTimeInterval(2)
        while await queue.waitingWorkerCount != count {
            if Date() >= deadline {
                XCTFail("Expected \(count) waiting workers")
                await queue.finish()
                return
            }
            await Task.yield()
        }
    }

    func testCancellationReleasesAllBlockedProducersAndDiscardsBuffer() async {
        let queue = SpeakerSegmenterOutputQueue<Int>(capacity: 2)
        await queue.push(1)
        await queue.push(2)
        let first = Task { await queue.push(3) }
        let second = Task { await queue.push(4) }
        await waitForWorkers(queue, count: 2)
        first.cancel()
        await waitForWorkers(queue, count: 0)
        await first.value
        await second.value
        await queue.push(5)
        let value = await queue.next()
        XCTAssertNil(value)
    }

    func testCancellationReleasesConsumersOnEmptyQueue() async {
        let queue = SpeakerSegmenterOutputQueue<Int>(capacity: 1)
        let first = Task { await queue.next() }
        let second = Task { await queue.next() }
        await waitForWorkers(queue, count: 2)
        first.cancel()
        await waitForWorkers(queue, count: 0)
        let values = await [first.value, second.value]
        XCTAssertEqual(values, [nil, nil])
        await queue.finish()
    }

    func testNormalFinishDrainsBufferedOutputsInOrderOnlyOnce() async {
        let queue = SpeakerSegmenterOutputQueue<Int>(capacity: 2)
        await queue.push(1)
        await queue.push(2)
        await queue.finish()
        await queue.finish()
        await queue.push(3)
        let values = await [queue.next(), queue.next(), queue.next()]
        XCTAssertEqual(values, [1, 2, nil])
    }
}
