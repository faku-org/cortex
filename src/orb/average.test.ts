import { expect, test } from 'bun:test'
import { average } from './average'

test('the last row of WebGL is the first of the image', () => {
  const sum = Uint16Array.from([10, 0, 0, 255, 20, 0, 0, 255])
  expect([...average(sum, 1, 1, 2)]).toEqual([20, 0, 0, 255, 10, 0, 0, 255])
})

test('a half transparent pixel keeps its full colour', () => {
  // Two frames of a colour that is there by half: 100 of 128 is 199 of 255.
  const sum = Uint16Array.from([200, 0, 100, 256])
  expect([...average(sum, 2, 1, 1)]).toEqual([199, 0, 100, 128])
})

test('nothing stays nothing', () => {
  expect([...average(new Uint16Array(4), 4, 1, 1)]).toEqual([0, 0, 0, 0])
})
