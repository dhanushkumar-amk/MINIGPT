import assert from 'node:assert/strict'
import test from 'node:test'
import { formatGenerationPrompt, resolvePromptMode, wikipediaTrainingTokens } from '../src/generation.ts'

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

test('QA adaptation takes precedence over inherited Wikipedia provenance in auto mode', () => {
  const adapted = { checkpoint: 'experiments/wikitext_qa/best.pt', checkpoint_metadata: { qa_finetuned: true, cumulative_wikipedia_training_targets: 21000000 } }
  assert.equal(resolvePromptMode('auto', adapted), 'chat')
  assert.equal(formatGenerationPrompt('hi', 'auto', adapted), '<bos>\n<user>\nhi\n<assistant>\n')
  assert.equal(resolvePromptMode('completion', adapted), 'completion')
  const olderAdaptation = { checkpoint_metadata: { qa_finetuned: true, wikipedia_pretraining_targets: 21000000 } }
  assert.equal(resolvePromptMode('auto', olderAdaptation), 'chat')
  assert.equal(wikipediaTrainingTokens(olderAdaptation), 21000000)
})
