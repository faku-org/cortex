import { describe, expect, test } from 'bun:test'
import { validateScript } from './exec-cli.ts'

describe('validateScript empty numeric literals', () => {
  test.each([
    'return String(BigInt("") + BigInt("39"));',
    'return String(BigInt( "" ));',
    'return String(Number(""));',
    'return String(parseInt(""));',
    "return String(parseFloat(''));",
    'return String(BigInt(``));',
  ])('invalid: %s', (code) => {
    expect(validateScript(code)).toContain('literal numérico vacío')
  })

  test.each([
    'return String(BigInt("0"));',
    'return String(BigInt("12") + BigInt("39"));',
    'return String("");',
    'return String("12");',
  ])('valid: %s', (code) => {
    expect(validateScript(code)).toBeNull()
  })
})
