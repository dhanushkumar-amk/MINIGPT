export type PromptMode = 'auto' | 'chat' | 'completion'
type ModelHint = Record<string, any> | null

export function wikipediaTrainingTokens(model: ModelHint): number {
  return Number(model?.checkpoint_metadata?.cumulative_wikipedia_training_targets ?? model?.checkpoint_metadata?.wikipedia_pretraining_targets ?? 0)
}

export function resolvePromptMode(mode: PromptMode, model: ModelHint): 'chat' | 'completion' {
  if (mode !== 'auto') return mode
  if (model?.checkpoint_metadata?.qa_finetuned) return 'chat'
  return wikipediaTrainingTokens(model) > 0 || String(model?.checkpoint ?? '').includes('wikitext_') ? 'completion' : 'chat'
}

export function formatGenerationPrompt(text: string, mode: PromptMode, model: ModelHint, catalog = false): string {
  if (!catalog && resolvePromptMode(mode, model) === 'completion') {
    return text.startsWith('<bos>') ? text : `<bos>${text}`
  }
  return `<bos>\n<user>\n${text.trim()}\n<assistant>\n`
}
