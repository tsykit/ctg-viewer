# CTG判読ビューア / CTG viewer

分娩中CTGの公開記録で、公開されたAIモデルが何を見て、どう判定したかを確かめるビューアです。自分のCTGを、数値データか写真から読み込むこともできます。

A Japanese-language viewer that shows, step by step, how published CTG models judge a labour CTG. You can also open your own CTG from a data file or a photo.

- **研究・教育用です。診療には使用しないでください。** For research and education only. Not a medical device, not for clinical use.
- 読み込んだCTGはブラウザの中だけで処理し、送信も保存もしません。 Your own CTG is processed inside the browser. It is not uploaded or stored.
- 「再現モデル」は、公開コードや論文の説明をもとに私たちが学習し直したものです。元の著者のモデルではありません。 Models marked as re-creations were trained by us from published designs. They are not the original authors' models.
- 学習と評価は CTU-UHB の536例で、pH 7.05未満は38例だけです。モデル間の差の多くは誤差の範囲です。 All scores come from 536 CTU-UHB recordings with only 38 cases of pH below 7.05, so most differences between models are within the margin of error.

There is no server and no build step: it is a static site. See [NOTICE.md](NOTICE.md) for sources and licences.
