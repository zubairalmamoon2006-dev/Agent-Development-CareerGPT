import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface MarkdownProps {
  content: string;
}

/**
 * Renders the assistant's markdown answer inside a chat bubble.
 *
 * Why this exists: the backend returns real markdown (`### heading`,
 * `**bold**`, `* bullets`, blank lines), but rendering it as plain HTML
 * collapses every newline into a space, producing one congested paragraph.
 * react-markdown turns it into real elements, and `prose` gives them
 * sensible vertical rhythm (spacing between paragraphs/list items).
 */
export function Markdown({ content }: MarkdownProps) {
  return (
    <div className="prose prose-sm max-w-none break-words text-gray-700
                    prose-p:my-2 prose-p:leading-relaxed
                    prose-ul:my-2 prose-ol:my-2
                    prose-li:my-1 prose-li:leading-relaxed
                    prose-headings:mt-3 prose-headings:mb-1.5
                    prose-h3:text-[0.95em] prose-h4:text-[0.9em]
                    prose-strong:text-gray-900
                    prose-code:text-[0.85em] prose-code:px-1 prose-code:py-0.5
                    prose-code:rounded prose-code:bg-gray-100 prose-code:text-gray-800
                    prose-pre:bg-gray-900">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
    </div>
  );
}
