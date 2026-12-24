module Jekyll
  # The BibTeX that people copy holds the usual fields only. All others in papers.bib are for this site.
  module HideCustomBibtex
    BIBTEX_FIELDS = %w[
      author title booktitle journal publisher volume number pages year month
      doi eprint archiveprefix primaryclass url note
    ].freeze

    def hideCustomBibtex(input)
      # An arXiv number is only useful to others under its usual name.
      input = input.sub(/^(\s*)arxiv\s*=\s*(\{.*\}),?$/, "\\1eprint = \\2,\n\\1archiveprefix = {arXiv},") unless input =~ /^\s*eprint\s*=/

      kept = input.lines.select do |line|
        field = line[/^\s*(\w+)\s*=/, 1]
        field.nil? || BIBTEX_FIELDS.include?(field.downcase)
      end

      # Clean superscripts in author lists
      kept.map { |line| line =~ /^\s*author\s*=/ ? line.gsub(/[*†‡§¶‖&^]/, '') : line }.join
    end
  end
end

Liquid::Template.register_filter(Jekyll::HideCustomBibtex)
