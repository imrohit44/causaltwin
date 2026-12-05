import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  ChevronDown,
  Github,
  Linkedin,
  Menu,
  Search,
  X,
} from 'lucide-react';
import HomepageSection from './sections/HomepageSection';
import ProblemSection from './sections/ProblemSection';
import HowItWorksSection from './sections/HowItWorksSection';
import CoreConceptsSection from './sections/CoreConceptsSection';
import ArchitectureSection from './sections/ArchitectureSection';
import TechnologyChoicesSection from './sections/TechnologyChoicesSection';
import FactoryDemonstrationSection from './sections/FactoryDemonstrationSection';
import GenericDatasetWorkflowSection from './sections/GenericDatasetWorkflowSection';
import McpIntegrationSection from './sections/McpIntegrationSection';
import ApiReferenceSection from './sections/ApiReferenceSection';
import LimitationsSection from './sections/LimitationsSection';
import RoadmapSection from './sections/RoadmapSection';
import GettingStartedSection from './sections/GettingStartedSection';

const pages = [
  ['overview', 'Overview', 'Introduction', HomepageSection],
  ['problem', 'Why causal investigation?', 'Introduction', ProblemSection],
  ['how-it-works', 'Investigation workflow', 'Investigation', HowItWorksSection],
  ['core-concepts', 'Core concepts', 'Core concepts', CoreConceptsSection],
  ['architecture', 'Architecture', 'Engineering', ArchitectureSection],
  ['technology-choices', 'Technology choices', 'Engineering', TechnologyChoicesSection],
  ['factory-demonstration', 'Factory demonstration', 'Working with data', FactoryDemonstrationSection],
  ['generic-dataset-workflow', 'Generic dataset workflow', 'Working with data', GenericDatasetWorkflowSection],
  ['mcp-integration', 'MCP integration', 'Integrations', McpIntegrationSection],
  ['api-reference', 'API reference', 'Integrations', ApiReferenceSection],
  ['limitations', 'Limitations and assumptions', 'Engineering', LimitationsSection],
  ['roadmap', 'Project direction', 'Engineering', RoadmapSection],
  ['getting-started', 'Getting started', 'Get started', GettingStartedSection],
] as const;

type PageId = (typeof pages)[number][0];
type NavEntry = { id: PageId | string; label: string; page?: boolean };
const navigationGroups: { title: string; entries: NavEntry[] }[] = [
  { title: 'Introduction', entries: [
    { id: 'overview', label: 'CausalTwin at a glance', page: true },
    { id: 'problem', label: 'Why causal investigation?', page: true },
  ] },
  { title: 'Get started', entries: [
    { id: 'getting-started', label: 'Install and run locally', page: true },
    { id: 'start-troubleshoot', label: 'Configuration and troubleshooting' },
  ] },
  { title: 'Core concepts', entries: [
    { id: 'core-concepts', label: 'Concepts and terminology', page: true },
    { id: 'concept-correlation-causation', label: 'Correlation and causation' },
    { id: 'concept-pag', label: 'PAGs and graph marks' },
    { id: 'concept-identifiability', label: 'Identifiability' },
  ] },
  { title: 'Working with data', entries: [
    { id: 'generic-dataset-workflow', label: 'Dataset workflow', page: true },
    { id: 'workflow-measurements', label: 'Measurement ingestion' },
    { id: 'workflow-events', label: 'Events and time alignment' },
    { id: 'factory-demonstration', label: 'Factory demonstration', page: true },
  ] },
  { title: 'Discovery and investigation', entries: [
    { id: 'how-it-works', label: 'Investigation workflow', page: true },
    { id: 'workflow-discovery', label: 'Causal discovery methods' },
    { id: 'workflow-graph', label: 'Inspecting graph endpoints' },
    { id: 'workflow-estimation', label: 'Observational effect estimation' },
  ] },
  { title: 'Intervention analysis', entries: [
    { id: 'workflow-simulation', label: 'What-if simulation' },
    { id: 'workflow-recommendation', label: 'Constrained recommendations' },
    { id: 'workflow-snapshots', label: 'Graph snapshots and comparison' },
  ] },
  { title: 'Integrations', entries: [
    { id: 'api-reference', label: 'HTTP API reference', page: true },
    { id: 'mcp-integration', label: 'Local MCP server', page: true },
  ] },
  { title: 'Engineering', entries: [
    { id: 'architecture', label: 'System architecture', page: true },
    { id: 'technology-choices', label: 'Technology choices', page: true },
    { id: 'limitations', label: 'Limitations and assumptions', page: true },
    { id: 'roadmap', label: 'Proposed improvements', page: true },
  ] },
];

function Brand() {
  return <a className="brand" href="#overview" aria-label="CausalTwin documentation home">
    <span className="brand-mark" aria-hidden="true"><BookOpen size={17} strokeWidth={1.8}/></span>
    <span>Causal<span className="brand-accent">Twin</span><small>DEVELOPER GUIDE</small></span>
  </a>;
}

export default function App() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeSection, setActiveSection] = useState<PageId>('overview');
  const [activeAnchor, setActiveAnchor] = useState<string>('overview');
  const [search, setSearch] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);
  const closeMenu = () => setMobileOpen(false);

  useEffect(() => {
    let frame = 0;
    const updateActiveSection = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const atPageEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4;
        if (atPageEnd) {
          setActiveSection(pages[pages.length - 1][0]);
          setActiveAnchor(pages[pages.length - 1][0]);
          return;
        }
        const activationLine = window.scrollY + 118;
        let current: PageId = pages[0][0];
        for (const [id] of pages) {
          const section = document.getElementById(id);
          if (section && section.getBoundingClientRect().top + window.scrollY <= activationLine) current = id;
        }
        setActiveSection(current);
        let currentAnchor = pages[0][0] as string;
        const anchors = navigationGroups.flatMap(group => group.entries.map(entry => entry.id))
          .map(id => ({ id, target: document.getElementById(id) }))
          .filter((item): item is { id: string; target: HTMLElement } => item.target !== null)
          .sort((a, b) => a.target.getBoundingClientRect().top - b.target.getBoundingClientRect().top);
        for (const { id, target } of anchors) {
          if (target.getBoundingClientRect().top <= 118) currentAnchor = id;
        }
        setActiveAnchor(currentAnchor);
      });
    };
    updateActiveSection();
    window.addEventListener('scroll', updateActiveSection, { passive: true });
    window.addEventListener('resize', updateActiveSection);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('scroll', updateActiveSection);
      window.removeEventListener('resize', updateActiveSection);
    };
  }, []);

  useEffect(() => {
    const targetId = decodeURIComponent(window.location.hash.slice(1));
    if (!targetId) return;
    const target = document.getElementById(targetId);
    if (!target) return;
    target.scrollIntoView({ block: 'start', behavior: 'instant' });
    setActiveAnchor(targetId);
    const parentPage = pages.find(([id]) => id === targetId);
    if (parentPage) setActiveSection(parentPage[0]);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        searchRef.current?.focus();
      }
      if (event.key === 'Escape') setSearch('');
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => {
    const main = document.querySelector('.main-content');
    if (!main) return;
    const blocks = Array.from(main.querySelectorAll<HTMLPreElement>('pre'));
    for (const block of blocks) {
      if (block.querySelector('.copy-code')) continue;
      const codeText = block.querySelector('code')?.innerText ?? block.innerText;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'copy-code';
      button.textContent = 'Copy';
      button.setAttribute('aria-label', 'Copy code block');
      button.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(codeText);
        } catch {
          const field = document.createElement('textarea');
          field.value = codeText;
          field.style.position = 'fixed';
          field.style.opacity = '0';
          document.body.appendChild(field);
          field.select();
          document.execCommand('copy');
          field.remove();
        }
        button.textContent = 'Copied';
        window.setTimeout(() => { button.textContent = 'Copy'; }, 1500);
      });
      block.appendChild(button);
    }
  }, []);

  const searchResults = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return [];
    const terms = query.split(/\s+/).filter(Boolean);
    return pages.flatMap(([id, title]) => {
      const section = document.getElementById(id);
      const content = section?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
      const normalized = content.toLowerCase();
      if (!section || !terms.every(term => normalized.includes(term))) return [];
      const firstTermIndex = normalized.indexOf(terms[0]);
      const from = Math.max(0, content.lastIndexOf('.', firstTermIndex) + 1);
      const to = content.indexOf('.', firstTermIndex);
      const snippet = content.slice(from, to > from ? to + 1 : Math.min(content.length, from + 150)).trim();
      return [{ id, title, snippet: snippet || content.slice(0, 150) }];
    }).slice(0, 8);
  }, [search]);

  const activePage = pages.find(([id]) => id === activeSection) ?? pages[0];
  const activeGroup = navigationGroups.find(group => group.entries.some(entry => entry.id === activeSection))?.title ?? activePage[2];
  const pagerIndex = pages.findIndex(([id]) => id === activeSection);
  const previous = pagerIndex > 0 ? pages[pagerIndex - 1] : null;
  const next = pagerIndex < pages.length - 1 ? pages[pagerIndex + 1] : null;

  const openAnchor = (id: string, pageId?: PageId) => {
    setSearch('');
    closeMenu();
    setActiveAnchor(id);
    if (pageId) setActiveSection(pageId);
    window.location.hash = id;
  };

  return <div className="site-shell">
    <header className="topbar">
      <Brand />
      <span className="topbar-note">A practical guide to causal investigation</span>
      <nav className="header-links" aria-label="External project links">
        <a href="https://github.com/imrohit44/causaltwin" target="_blank" rel="noopener noreferrer" aria-label="CausalTwin on GitHub" title="GitHub"><Github size={17} aria-hidden="true"/></a>
        <a href="https://www.linkedin.com/in/rohitmohan-dev/" target="_blank" rel="noopener noreferrer" aria-label="Rohit Mohan on LinkedIn" title="LinkedIn"><Linkedin size={17} aria-hidden="true"/></a>
      </nav>
      <button className="menu-toggle" type="button" aria-label={mobileOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={mobileOpen} onClick={() => setMobileOpen(value => !value)}>
        {mobileOpen ? <X size={19}/> : <Menu size={19}/>}
      </button>
    </header>

    <div className="page-grid">
      <aside className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`} aria-label="Documentation navigation">
        <div className="sidebar-heading"><BookOpen size={15}/><span>DOCUMENTATION</span></div>
        <div className="doc-search">
          <label htmlFor="doc-search-input"><Search size={14}/><span className="visually-hidden">Search documentation</span></label>
          <input id="doc-search-input" ref={searchRef} type="search" value={search} onChange={event => setSearch(event.target.value)} placeholder="Search documentation" autoComplete="off" aria-keyshortcuts="Control+K Meta+K"/>
          <kbd>Ctrl K</kbd>
        </div>
        {search.trim() ? <div className="doc-search-results" role="region" aria-label="Search results">
          <div className="search-results-title">{searchResults.length ? `${searchResults.length} matching sections` : 'No matching sections'}</div>
          {searchResults.map(result => <button key={result.id} type="button" onClick={() => openAnchor(result.id, result.id as PageId)}><b>{result.title}</b><span>{result.snippet}</span></button>)}
        </div> : <nav className="doc-navigation">
          {navigationGroups.map(group => <details className="nav-group" open key={group.title}>
            <summary>{group.title}<ChevronDown size={13}/></summary>
            <div className="nav-group-links">{group.entries.map(entry => {
              const selected = activeAnchor === entry.id;
              return <a key={`${group.title}-${entry.id}`} href={`#${entry.id}`} className={`${selected ? 'current' : ''} ${entry.page ? 'nav-page' : 'nav-topic'}`} aria-current={selected ? 'location' : undefined} onClick={() => { setActiveAnchor(entry.id); if (entry.page) setActiveSection(entry.id as PageId); closeMenu(); }}>
                {entry.page && <span className="nav-index">{String(pages.findIndex(([id]) => id === entry.id) + 1).padStart(2, '0')}</span>}{entry.label}
              </a>;
            })}</div>
          </details>)}
        </nav>}
        <div className="sidebar-foot"><span className="status-dot"/> Independent project website</div>
      </aside>

      <main id="main-content" className="main-content">
        <div className="breadcrumbs"><span>CAUSALTWIN</span><ArrowRight size={13}/><span>{activeGroup.toUpperCase()}</span><ArrowRight size={13}/><b>{activePage[1].toUpperCase()}</b></div>

        {pages.map(([id, title, , Component], index) => <div className="doc-page" key={id}>
          <Component />
          <nav className="page-navigation" aria-label={`${title} page navigation`}>
            {previous && <a href={`#${previous[0]}`} onClick={() => setActiveSection(previous[0])}><span><ArrowLeft size={13}/> PREVIOUS</span><b>{previous[1]}</b></a>}
            <span className="page-progress">{String(index + 1).padStart(2, '0')} / {String(pages.length).padStart(2, '0')}</span>
            {next && <a href={`#${next[0]}`} onClick={() => setActiveSection(next[0])}><span>NEXT <ArrowRight size={13}/></span><b>{next[1]}</b></a>}
          </nav>
        </div>)}

        <footer className="site-footer"><Brand/><p>Implementation guide for an evidence-led causal investigation project.</p><a href="#overview">Back to top ↑</a></footer>
      </main>
    </div>
  </div>;
}
