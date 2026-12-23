---
layout: site
permalink: /publications/
title: Publications
description: "Papers and preprints by Nguyen Hong Phuc on Wi-Fi sensing, semantic communications and smart aquaculture."
nav: true
nav_order: 2
card: publications
---

{% capture says %}<p>Most of these ask the same question: how much does a sensor need to send for the other side to understand it? You can <a href="{{ '/research/' | relative_url }}">try some of the ideas</a>. Citations are on <a href="https://scholar.google.com/citations?user={{ site.scholar_userid }}">Google Scholar</a>.</p>{% endcapture %}
{% include page_head.liquid pose='read' w='361' title='Publications' text=says %}

<div class="choice filters" id="paper-filter" role="group" aria-label="Filter papers">
  <button type="button" data-filter="all" aria-pressed="true">All</button>
  <button type="button" data-filter="first" aria-pressed="false">First author</button>
  <button type="button" data-filter="wifi" aria-pressed="false">Wi-Fi sensing</button>
  <button type="button" data-filter="semcom" aria-pressed="false">Semantic communications</button>
  <button type="button" data-filter="aqua" aria-pressed="false">Aquaculture</button>
</div>

<h2 class="sr">Papers</h2>
<div class="papers" id="paper-list">{% bibliography --group_by none %}</div>
