# Links to other sites open in a new tab.
Jekyll::Hooks.register [:pages, :documents], :post_render do |page|
  next unless page.output_ext == ".html"

  home = page.site.config["url"]
  page.output = page.output.gsub(/<a\b([^>]*?)href="(https?:[^"]+)"([^>]*)>/m) do |link|
    before, address, after = Regexp.last_match.captures
    next link if address.start_with?(home) || (before + after).include?("target=")

    %(<a#{before}href="#{address}" target="_blank" rel="noopener"#{after}>)
  end
end
