# phucngvinuni.github.io

The website of Nguyen Hong Phuc. It is built with [Jekyll](https://jekyllrb.com/) and published by GitHub Actions whenever `main` changes.

## Updating the content

| To change                  | Edit                                                                                        |
| :------------------------- | :------------------------------------------------------------------------------------------ |
| The home page              | `_pages/about.html`                                                                         |
| The Research page          | `_pages/research.html`                                                                      |
| The story in panels        | The texts are in `_pages/story.html`, the drawings in `_room/story.js`                      |
| The one-page summary       | `_pages/summary.html`. Then run `_room/summary.py`, which prints it to the PDF              |
| A paper                    | `_bibliography/papers.bib`. The order in the file is the order on the page                  |
| News                       | Copy a file in `_news/`, change the date and the text. The newest five are on the home page |
| A project                  | `_projects/`. `category: research` or `work`, sorted by `importance`                        |
| The CV page                | `_data/cv.yml`                                                                              |
| The CV as a PDF            | Replace `assets/pdf/NguyenHongPhuc_CV.pdf` and keep the name                                |
| Rankings beside a venue    | `_data/venues.yml`                                                                          |
| Colors, type and layout    | `assets/css/site.css`. The colors are at the top, once for paper and once for Wi-Fi view    |
| The room, game and figures | `_room/`, see the README there                                                              |

### Papers

These fields in `papers.bib` are only for the site and never show up in the BibTeX that people copy:

- `home={1}` puts the paper on the home page
- `topic={wifi semcom aqua wireless}` is what the filter on the Publications page uses
- `drawing={sempose}` is the picture in `assets/img/papers`, and `drawing_note={...}` says what it shows. A paper without a drawing works too. New ones are made in `_room/drawings.js`
- `tldr={...}` is the sentence under the authors
- `demo={chronosc}` links to that part of the Research page

**Unpublished papers never name their venue.** Write `note={Under major revision}` or `note={Preprint, under review}` and nothing else. `bin/check-venues.mjs` looks for mistakes in `papers.bib`, on the pages, in the CV and in the summary, and the check on GitHub fails if it finds one.

## Running it on your computer

```bash
bundle install
bundle exec jekyll serve
```

The site is then at <http://localhost:4000>. Before you push:

```bash
npm ci
npx prettier . --write
bundle exec jekyll build && node bin/check-links.mjs && node bin/check-venues.mjs
```

## Credits

The site grew out of the [al-folio](https://github.com/alshedivat/al-folio) theme, whose license is in `LICENSE`. The typefaces are Be Vietnam Pro, JetBrains Mono and Room Serif, which is a small cut of Source Serif 4. All are under the SIL Open Font License (`assets/fonts`). The digits on the page of the neural network are from [MNIST](https://en.wikipedia.org/wiki/MNIST_database). The page "Wave at me" follows SoundWave by Microsoft Research (2012). The character, the rooms and all drawings were made for this site.
