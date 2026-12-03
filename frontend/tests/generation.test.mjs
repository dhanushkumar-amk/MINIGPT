import assert from 'node:assert/strict'
import test from 'node:test'
import { formatGenerationPrompt, resolvePromptMode } from '../src/generation.ts'

const wiki = { checkpoint_metadata: { cumulative_wikipedia_training_targets: 11000000 } }

test('Wikipedia prompts use BOS and preserve completion whitespace without chat markers', () => {
  assert.equal(resolvePromptMode('auto', wiki), 'completion')
  assert.equal(formatGenerationPrompt('A computer is ', 'auto', wiki), '<bos>A computer is ')
  assert.equal(formatGenerationPrompt('<bos>A computer is', 'auto', wiki), '<bos>A computer is')
})

test('QA and explicit chat modes retain the trained chat template', () => {
  const expected = '<bos>\n<user>\nhi\n<assistant>\n'
  assert.equal(formatGenerationPrompt(' hi ', 'auto', null), expected)
  assert.equal(formatGenerationPrompt(' hi ', 'chat', wiki), expected)
})

test('An explicit completion choice works with QA models and older WikiText paths', () => {
  assert.equal(formatGenerationPrompt('Hello', 'completion', null), '<bos>Hello')
  assert.equal(resolvePromptMode('auto', { checkpoint: 'experiments/wikitext_1m/model.pt' }), 'completion')
})

test('Catalog lookup still receives an extractable user question with a Wikipedia model', () => {
  assert.equal(formatGenerationPrompt('What is SQL?', 'auto', wiki, true), '<bos>\n<user>\nWhat is SQL?\n<assistant>\n')
})
