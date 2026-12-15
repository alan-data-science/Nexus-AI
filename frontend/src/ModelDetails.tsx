const LABELS: Record<string, string> = {
  architecture: 'Architecture',
  parameters: 'Parameters',
  layers: 'Layers',
  heads: 'Attention heads',
  width: 'Hidden width',
  context_tokens: 'Context',
  vocab_size: 'Vocabulary',
  tokenizer: 'Tokenizer',
  dataset: 'Dataset',
  training_steps: 'Training steps',
  validation_loss: 'Validation loss',
  validation_perplexity: 'Perplexity',
  trained_on: 'Trained on',
  precision: 'Precision',
  checkpoint_mb: 'Checkpoint size',
  license: 'License',
}

function formatValue(key: string, value: unknown): string {
  if (typeof value !== 'number') return String(value)
  if (key === 'parameters') {
    return value >= 1e6 ? `${(value / 1e6).toFixed(1)}M` : `${(value / 1e3).toFixed(0)}K`
  }
  if (key === 'checkpoint_mb') return `${value} MB`
  if (key === 'context_tokens') return `${value.toLocaleString()} tokens`
  return value.toLocaleString()
}

/** Compact spec list for a model card; unknown or empty fields are skipped. */
export function ModelDetails({ details }: { details?: Record<string, unknown> }) {
  const rows = Object.entries(details ?? {}).filter(
    ([key, value]) => key in LABELS && value !== null && value !== undefined && value !== '',
  )
  if (!rows.length) return null
  return (
    <dl className="model-details">
      {rows.map(([key, value]) => (
        <div key={key}><dt>{LABELS[key]}</dt><dd>{formatValue(key, value)}</dd></div>
      ))}
    </dl>
  )
}
