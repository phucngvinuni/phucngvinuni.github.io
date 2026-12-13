---
layout: default
title: news
permalink: /news/
description: "Research news, paper acceptances and awards from Nguyen Hong Phuc."
---

<div class="post folio-news">
  <header class="folio-mast">
    <p class="folio-kicker">Timeline</p>
    <h1 class="post-title">News</h1>
    <p class="folio-deck">Paper acceptances, grants and other milestones from my undergraduate years.</p>
  </header>

  <div class="news">
    {% assign newest_first = site.news | sort: 'date' | reverse %}
    {% assign news_years = newest_first | group_by_exp: "item", "item.date | date: '%Y'" %}
    {% for year in news_years %}
      <section class="news-year" aria-labelledby="year-{{ year.name }}">
        <h2 id="year-{{ year.name }}">{{ year.name }}</h2>
        <ol class="news-list">
          {% for item in year.items %}
            <li>
              <time datetime="{{ item.date | date: '%Y-%m-%d' }}">{{ item.date | date: '%b %d' }}</time>
              <div>
                {% if item.inline %}
                  {{ item.content | emojify }}
                {% else %}
                  <a class="news-title" href="{{ item.url | relative_url }}">{{ item.title | escape }}</a>
                {% endif %}
              </div>
            </li>
          {% endfor %}
        </ol>
      </section>
    {% else %}
      <p>No news yet.</p>
    {% endfor %}
  </div>
</div>
