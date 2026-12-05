import { useState, type ReactNode } from 'react';

export function SectionHeader({ number, title, intro }: { number: string; title: string; intro?: string }) {
  return <div className="doc-section-header"><div className="section-heading"><span className="section-number">{number}</span><h2>{title}</h2></div>{intro && <p className="section-intro">{intro}</p>}</div>;
}

export function InfoCallout({ label, children, tone = 'plain' }: { label: string; children: ReactNode; tone?: 'plain' | 'caution' }) {
  return <aside className={`info-callout ${tone}`}><span>{label}</span><div>{children}</div></aside>;
}

export function CodeBlock({ code, language = 'text' }: { code: string; language?: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
    } catch {
      const field = document.createElement('textarea');
      field.value = code;
      field.style.position = 'fixed';
      field.style.opacity = '0';
      document.body.appendChild(field);
      field.select();
      document.execCommand('copy');
      field.remove();
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return <pre className="doc-code" data-language={language}><code>{highlight(code, language)}</code><button type="button" className="copy-code" onClick={copy} aria-label={copied ? 'Code copied' : 'Copy code'}>{copied ? 'Copied' : 'Copy'}</button></pre>;
}

function highlight(code: string, language: string): ReactNode[] {
  const parts = code.split(/("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#[^\n]*|\/\/[^\n]*|\b(?:true|false|null|none|True|False|None|GET|POST|PUT|DELETE|PATCH|uv|uvicorn|npm|python|python3|py|curl|cd|export|set)\b|--[\w-]+|\b\d+(?:\.\d+)?\b)/g);
  return parts.map((part, index) => {
    let tokenClass = '';
    if (/^("|'|`)/.test(part)) tokenClass = 'code-string';
    else if (/^(#|\/\/)/.test(part)) tokenClass = 'code-comment';
    else if (/^--[\w-]+$/.test(part)) tokenClass = 'code-flag';
    else if (/^\d/.test(part)) tokenClass = 'code-number';
    else if (/^(true|false|null|none|True|False|None)$/.test(part)) tokenClass = 'code-literal';
    else if (/^(GET|POST|PUT|DELETE|PATCH)$/.test(part)) tokenClass = 'code-method';
    else if (/^(uv|uvicorn|npm|python|python3|py|curl|cd|export|set)$/.test(part)) tokenClass = 'code-command';
    return tokenClass ? <span key={`${language}-${index}`} className={tokenClass}>{part}</span> : part;
  });
}

export interface Concept {
  id: string;
  title: string;
  status: 'Implemented' | 'Partially supported' | 'Theoretical background';
  meaning: ReactNode;
  technical: ReactNode;
  why: ReactNode;
  example: ReactNode;
}

export function ConceptCard({ concept }: { concept: Concept }) {
  return <article id={concept.id} className="concept-card">
    <div className="concept-title"><h3>{concept.title}</h3><span className={`implementation-status ${concept.status.toLowerCase().replace(/ /g, '-')}`}>{concept.status}</span></div>
    <dl>
      <div><dt>What it means</dt><dd>{concept.meaning}</dd></div>
      <div><dt>Technical explanation</dt><dd>{concept.technical}</dd></div>
      <div><dt>Why CausalTwin uses it</dt><dd>{concept.why}</dd></div>
      <div><dt>Practical example</dt><dd>{concept.example}</dd></div>
    </dl>
  </article>;
}

export interface WorkflowStageData {
  id: string;
  title: string;
  role: string;
  inputs: ReactNode;
  does: ReactNode;
  produces: ReactNode;
  necessity: ReactNode;
  usedBy: ReactNode;
}

export function WorkflowStage({ stage, index }: { stage: WorkflowStageData; index: number }) {
  return <article id={stage.id} className="workflow-stage">
    <div className="workflow-stage-marker"><span>{String(index + 1).padStart(2, '0')}</span><i /></div>
    <div className="workflow-stage-body">
      <div className="workflow-stage-title"><div><span>{stage.role}</span><h3>{stage.title}</h3></div></div>
      <dl className="stage-details">
        <div><dt>Inputs</dt><dd>{stage.inputs}</dd></div>
        <div><dt>What it does</dt><dd>{stage.does}</dd></div>
        <div><dt>Produces</dt><dd>{stage.produces}</dd></div>
        <div><dt>Why it matters</dt><dd>{stage.necessity}</dd></div>
        <div><dt>Used by</dt><dd>{stage.usedBy}</dd></div>
      </dl>
    </div>
  </article>;
}
