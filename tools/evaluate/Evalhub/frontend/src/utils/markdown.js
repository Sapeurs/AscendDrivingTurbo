// 极简 Markdown 渲染器：只覆盖 evalscope 官方 readme 用到的语法
// （标题 / 有序无序列表 / 表格 / 代码块 / 引用 / 加粗 / 行内代码 / 链接 / 分隔线）。
// 先做 HTML 转义再拼装，避免原始 HTML 注入。
const escapeHtml = (s) =>
  String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')

function inline(s) {
  return escapeHtml(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img src="$2" alt="$1" style="max-width:100%;border-radius:4px;margin:4px 0">')
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/(^|[^*])\*([^*]+)\*/g, '$1<em>$2</em>')
}

export function renderMarkdown(md) {
  if (!md) return ''
  const lines = String(md).replace(/\r\n/g, '\n').split('\n')
  const out = []
  let inCode = false
  let codeBuf = []
  let listType = null
  let tableBuf = []

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`)
      listType = null
    }
  }
  const flushTable = () => {
    if (!tableBuf.length) return
    const cells = (line) =>
      line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim())
    const head = cells(tableBuf[0])
    const body = tableBuf.slice(1).filter((l) => !/^[\s:|-]+$/.test(l.replace(/\|/g, '')))
    let html = `<table><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join('')}</tr></thead><tbody>`
    for (const row of body) {
      html += `<tr>${cells(row).map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`
    }
    out.push(html + '</tbody></table>')
    tableBuf = []
  }

  for (const line of lines) {
    const t = line.trim()
    if (inCode) {
      if (t.startsWith('```')) {
        out.push(`<pre><code>${escapeHtml(codeBuf.join('\n'))}</code></pre>`)
        codeBuf = []
        inCode = false
      } else {
        codeBuf.push(line)
      }
      continue
    }
    if (t.startsWith('```')) {
      closeList()
      flushTable()
      inCode = true
      continue
    }
    if (t.startsWith('|')) {
      closeList()
      tableBuf.push(t)
      continue
    }
    flushTable()
    if (!t) {
      closeList()
      continue
    }
    const h = t.match(/^(#{1,6})\s+(.*)$/)
    if (h) {
      closeList()
      const level = h[1].length
      out.push(`<h${level}>${inline(h[2])}</h${level}>`)
      continue
    }
    if (/^(-{3,}|\*{3,})$/.test(t)) {
      closeList()
      out.push('<hr>')
      continue
    }
    const ul = t.match(/^[-*+]\s+(.*)$/)
    if (ul) {
      if (listType !== 'ul') {
        closeList()
        out.push('<ul>')
        listType = 'ul'
      }
      out.push(`<li>${inline(ul[1])}</li>`)
      continue
    }
    const ol = t.match(/^\d+[.)]\s+(.*)$/)
    if (ol) {
      if (listType !== 'ol') {
        closeList()
        out.push('<ol>')
        listType = 'ol'
      }
      out.push(`<li>${inline(ol[1])}</li>`)
      continue
    }
    const quote = t.match(/^>\s?(.*)$/)
    if (quote) {
      closeList()
      out.push(`<blockquote>${inline(quote[1])}</blockquote>`)
      continue
    }
    closeList()
    out.push(`<p>${inline(t)}</p>`)
  }
  flushTable()
  closeList()
  if (codeBuf.length) out.push(`<pre><code>${escapeHtml(codeBuf.join('\n'))}</code></pre>`)
  return out.join('\n')
}
