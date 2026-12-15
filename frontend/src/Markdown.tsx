import type { ReactNode } from 'react'

/**
 * Minimal, safe Markdown renderer for agent reports.
 * Supports headings, paragraphs, bullet lists, blockquotes, fenced code,
 * inline code, bold, and link text. Builds React elements only (no raw HTML),
 * so model or file content can never inject markup.
 */

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = []
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g
  let last = 0
  let match: RegExpExecArray | null
  let index = 0
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) nodes.push(text.slice(last, match.index))
    const token = match[0]
    const key = `${keyPrefix}-${index++}`
    if (token.startsWith('`')) nodes.push(<code key={key}>{token.slice(1, -1)}</code>)
    else if (token.startsWith('**')) nodes.push(<strong key={key}>{token.slice(2, -2)}</strong>)
    else nodes.push(<span key={key}>{token.slice(1, token.indexOf(']'))}</span>)
    last = match.index + token.length
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

export function Markdown({ source }: { source: string }) {
  const lines = source.replace(/\r\n/g, '\n').split('\n')
  const blocks: ReactNode[] = []
  let index = 0
  let key = 0

  while (index < lines.length) {
    const line = lines[index]
    const trimmed = line.trim()

    if (!trimmed) {
      index++
      continue
    }

    if (trimmed.startsWith('```')) {
      const code: string[] = []
      index++
      while (index < lines.length && !lines[index].trim().startsWith('```')) code.push(lines[index++])
      index++
      blocks.push(<pre key={key++} className="md-code">{code.join('\n')}</pre>)
      continue
    }

    const heading = /^(#{1,6})\s+(.*)$/.exec(trimmed)
    if (heading) {
      const level = Math.min(heading[1].length, 3)
      const content = renderInline(heading[2], `h${key}`)
      blocks.push(
        level === 1 ? <h3 key={key++} className="md-h1">{content}</h3>
          : level === 2 ? <h4 key={key++} className="md-h2">{content}</h4>
            : <h5 key={key++} className="md-h3">{content}</h5>,
      )
      index++
      continue
    }

    if (trimmed.startsWith('>')) {
      const quote: string[] = []
      while (index < lines.length && lines[index].trim().startsWith('>')) {
        quote.push(lines[index].trim().replace(/^>\s?/, ''))
        index++
      }
      blocks.push(
        <blockquote key={key++} className="md-quote">
          {quote.map((item, itemIndex) => (
            <span key={itemIndex}>{renderInline(item, `q${key}-${itemIndex}`)}<br /></span>
          ))}
        </blockquote>,
      )
      continue
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = []
      while (index < lines.length && /^[-*]\s+/.test(lines[index].trim())) {
        items.push(lines[index].trim().replace(/^[-*]\s+/, ''))
        index++
      }
      blocks.push(
        <ul key={key++} className="md-list">
          {items.map((item, itemIndex) => <li key={itemIndex}>{renderInline(item, `l${key}-${itemIndex}`)}</li>)}
        </ul>,
      )
      continue
    }

    const paragraph: string[] = []
    while (
      index < lines.length && lines[index].trim() &&
      !/^(#{1,6}\s|>|[-*]\s|```)/.test(lines[index].trim())
    ) {
      paragraph.push(lines[index].trim())
      index++
    }
    blocks.push(<p key={key++} className="md-p">{renderInline(paragraph.join(' '), `p${key}`)}</p>)
  }

  return <div className="markdown-report">{blocks}</div>
}
