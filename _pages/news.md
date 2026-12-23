---
layout: site
title: News
permalink: /news/
description: "Research news, paper acceptances and awards from Nguyen Hong Phuc."
card: news
---

{% capture says %}<p>Papers, awards and moves since I started at VinUniversity.</p>{% endcapture %}
{% include page_head.liquid pose='news' w='404' title='News' text=says %}

{% assign newest_first = site.news | sort: 'date' | reverse %}
{% assign news_years = newest_first | group_by_exp: "item", "item.date | date: '%Y'" %}
{% for year in news_years %}

<section class="year" aria-labelledby="year-{{ year.name }}">
  <h2 id="year-{{ year.name }}">{{ year.name }}</h2>
  <ul class="ledger short">
    {% for item in year.items %}
    <li>
      <time class="when" datetime="{{ item.date | date: '%Y-%m-%d' }}">{{ item.date | date: '%b %-d' }}</time>
      <div>{% if item.inline %}{{ item.content | emojify }}{% else %}<a href="{{ item.url | relative_url }}">{{ item.title | escape }}</a>{% endif %}</div>
    </li>
    {% endfor %}
  </ul>
</section>
{% endfor %}
