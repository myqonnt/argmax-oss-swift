//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import CoreML
@testable import WhisperKit
import XCTest

final class KVCacheWritebackTests: XCTestCase {
    func testSingleTokenFP16ForBundledModelShapes() throws {
        for width in [224, 448] {
            let key = try Buffer(channels: 5120, tokens: width, channelStride: width, seed: 1)
            let value = try Buffer(channels: 5120, tokens: width, channelStride: width, seed: 2)
            let keySlice = try Buffer(channels: 5120, tokens: 1, channelStride: 1, seed: 3)
            let valueSlice = try Buffer(channels: 5120, tokens: 1, channelStride: 1, seed: 4)
            assertWriteback(key, value, keySlice, valueSlice, at: [0, 1, width - 1])
        }
    }

    func testSingleTokenFP16WithIndependentStrides() throws {
        let key = try Buffer(tokens: 7, channelStride: 17, tokenStride: 2, seed: 5)
        let value = try Buffer(tokens: 7, channelStride: 23, tokenStride: 3, seed: 6)
        let keySlice = try Buffer(tokens: 1, channelStride: 3, seed: 7)
        let valueSlice = try Buffer(tokens: 1, channelStride: 5, seed: 8)
        assertWriteback(key, value, keySlice, valueSlice, at: [0, 3, 6])
    }

    func testMultiTokenSlicesWithContiguousAndStridedRows() throws {
        let key = try Buffer(tokens: 8, channelStride: 11, seed: 9)
        let value = try Buffer(tokens: 8, channelStride: 19, tokenStride: 2, seed: 10)
        let keySlice = try Buffer(tokens: 3, channelStride: 4, seed: 11)
        let valueSlice = try Buffer(tokens: 3, channelStride: 11, tokenStride: 3, seed: 12)
        assertWriteback(key, value, keySlice, valueSlice, at: [0, 2, 5])
    }

    func testFloat32WritebackUsesFourByteElements() throws {
        let key = try Buffer(tokens: 4, channelStride: 4, elementSize: 4, seed: 13)
        let value = try Buffer(tokens: 4, channelStride: 4, elementSize: 4, seed: 14)
        let keySlice = try Buffer(tokens: 1, channelStride: 1, elementSize: 4, seed: 15)
        let valueSlice = try Buffer(tokens: 1, channelStride: 1, elementSize: 4, seed: 16)
        assertWriteback(key, value, keySlice, valueSlice, at: [0, 3])
    }

    private func assertWriteback(_ key: Buffer, _ value: Buffer, _ keySlice: Buffer, _ valueSlice: Buffer, at indices: [Int]) {
        let keySliceBefore = keySlice.bytes()
        let valueSliceBefore = valueSlice.bytes()
        var expectedKey = key.bytes()
        var expectedValue = value.bytes()

        for index in indices {
            key.writeExpectedBytes(&expectedKey, from: keySlice, sourceBytes: keySliceBefore, at: index)
            value.writeExpectedBytes(&expectedValue, from: valueSlice, sourceBytes: valueSliceBefore, at: index)
            TextDecoder.updateKVCache(
                keyTensor: key.tensor, keySlice: keySlice.tensor,
                valueTensor: value.tensor, valueSlice: valueSlice.tensor, insertAtIndex: index
            )
            XCTAssertTrue(key.bytes() == expectedKey, "Key cache differs at token \(index)")
            XCTAssertTrue(value.bytes() == expectedValue, "Value cache differs at token \(index)")
        }

        XCTAssertTrue(keySlice.bytes() == keySliceBefore)
        XCTAssertTrue(valueSlice.bytes() == valueSliceBefore)
    }

    private struct Buffer {
        let tensor: MLMultiArray
        let storage: UnsafeMutableRawBufferPointer
        let channels: Int
        let tokens: Int
        let channelStride: Int
        let tokenStride: Int
        let elementSize: Int

        init(channels: Int = 4, tokens: Int, channelStride: Int, tokenStride: Int = 1, elementSize: Int = 2, seed: Int) throws {
            self.channels = channels
            self.tokens = tokens
            self.channelStride = channelStride
            self.tokenStride = tokenStride
            self.elementSize = elementSize

            let byteCount = ((channels - 1) * channelStride + (tokens - 1) * tokenStride + 1) * elementSize
            let bytes = UnsafeMutableRawBufferPointer.allocate(byteCount: byteCount, alignment: elementSize)
            // Interpret the cache as raw bytes so special FP16 bit patterns are checked too.
            bytes.initializeMemory(as: UInt8.self, repeating: UInt8(seed))
            for offset in stride(from: 0, to: byteCount, by: 31) {
                bytes[offset] = UInt8(truncatingIfNeeded: offset + seed)
            }
            do {
                tensor = try MLMultiArray(
                    dataPointer: bytes.baseAddress!,
                    shape: [1, NSNumber(value: channels), 1, NSNumber(value: tokens)],
                    dataType: elementSize == 2 ? .float16 : .float32,
                    strides: [
                        NSNumber(value: channelStride * channels), NSNumber(value: channelStride),
                        NSNumber(value: tokenStride * tokens), NSNumber(value: tokenStride)
                    ],
                    deallocator: { $0.deallocate() }
                )
            } catch {
                bytes.deallocate()
                throw error
            }
            storage = bytes
        }

        func bytes() -> [UInt8] {
            withExtendedLifetime(tensor) { Array(storage) }
        }

        func writeExpectedBytes(_ expected: inout [UInt8], from slice: Buffer, sourceBytes: [UInt8], at index: Int) {
            for channel in 0..<channels {
                for token in 0..<slice.tokens {
                    let sourceOffset = (channel * slice.channelStride + token * slice.tokenStride) * elementSize
                    let destinationOffset = (channel * channelStride + (index + token) * tokenStride) * elementSize
                    for byte in 0..<elementSize {
                        expected[destinationOffset + byte] = sourceBytes[sourceOffset + byte]
                    }
                }
            }
        }
    }
}
