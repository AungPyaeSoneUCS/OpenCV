# Myanmar font assets

Place a Unicode-compliant Myanmar TrueType font in this directory.

Preferred file name:

```
assets/fonts/Pyidaungsu-Regular.ttf
```

The project also checks the fallback locations listed in
`configs/default_config.yaml` (including the Windows font directory). If no
font is found, the generators raise a descriptive error.

## Download options

* Pyidaungsu (SIL Open Font License): <https://github.com/google/fonts/tree/main/ofl/pyidaungsu>
* Noto Sans Myanmar (SIL Open Font License): <https://fonts.google.com/noto/specimen/Noto+Sans+Myanmar>
* Padauk (SIL Open Font License): <https://software.sil.org/padauk/>

Download a `.ttf` file, copy it here, and keep the name referenced by the
configuration. Fonts are intentionally not committed to the repository. The
synthetic generator uses HarfBuzz + FreeType when available so that stacked
consonants (*Pat-sint*), upper diacritics (*Kinzi*), and lower medials are
shaped correctly; Pillow's basic layout is only a visual fallback.
