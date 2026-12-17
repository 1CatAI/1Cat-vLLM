<!-- markdownlint-disable MD033 MD041 -->

<p align="center">
  <img src="./assets/1cat-llm-logo.png" alt="1Cat-LLM logo" width="960">
</p>

<h1 align="center">1Cat-LLM</h1>

<h3 align="center">Make Volta Fast Again · Modern LLM inference for NVIDIA Tesla V100 / SM70</h3>

<p align="center">
  <a href="https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0"><img src="https://img.shields.io/badge/release-v1.6.0-2ea44f?style=flat-square" alt="Release v1.6.0"></a>
  <a href="http://156.226.174.161:48152/1.6.0/"><img src="https://img.shields.io/badge/benchmark%20report-1.6.0-ff8c00?style=flat-square" alt="1.6.0 benchmark report"></a>
  <img src="https://img.shields.io/badge/GPU-Tesla%20V100%20%7C%20SM70-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Tesla V100 / SM70">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square" alt="CUDA 12.8">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/1CatAI/1Cat-vLLM/stargazers"><img src="https://img.shields.io/github/stars/1CatAI/1Cat-vLLM?style=flat-square&logo=github" alt="GitHub stars"></a>
  <a href="#community"><img src="https://img.shields.io/badge/WeChat-YM__isi-07C160?style=flat-square&logo=wechat&logoColor=white" alt="WeChat community"></a>
  <a href="https://discord.gg/S5gQ4HBpp"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord community"></a>
</p>

<p align="center">
  <a href="#community"><b>💬 Community</b></a> ·
  <a href="#contributors"><b>🤝 Contributors</b></a> ·
  <a href="#tldr"><b>📌 TL;DR</b></a> ·
  <a href="#hardware-speed"><b>🖥️ Hardware → Speed</b></a> ·
  <a href="#demo"><b>🎬 Demo</b></a> ·
  <a href="#deepseek-rack"><b>🗄️ DeepSeek Rack</b></a> ·
  <a href="#news"><b>🔥 News</b></a> ·
  <a href="#qwen4"><b>🐱 Qwen4 Benchmarks</b></a> ·
  <a href="#quick-start"><b>⚡ Quick Start</b></a> ·
  <a href="https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0"><b>📦 Release</b></a> ·
  <a href="http://156.226.174.161:48152/1.6.0/"><b>📊 Full Report</b></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

> [!NOTE]
> **V2 Rewrite Update**: We are currently focused on finalizing **1Cat V2** — a ground-up rewrite built with a pure Rust serving layer and native SM70 CUDA kernels (zero Python / PyTorch / vLLM runtime dependencies). It is now in final hardware regression testing and coming soon.
>
> Huge thanks to everyone submitting high-quality issues and PRs on V1! PR reviews and merges on the V1 branch are temporarily slower while we wrap up V2, but key fixes and ideas from the community are actively tracked for V2. Join our [Discord](https://discord.gg/S5gQ4HBpp) or WeChat group below for updates and early testing.

<a id="community"></a>

## 💬 Join the Community

<table>
<tr>
<td width="44%" valign="middle">

**1Cat-LLM Open-Source Community** — Volta deployment, model support, benchmarks, bug reports and release previews.

1. **WeChat**: Add **`YM_isi`** (mention **1Cat-LLM** / **1Cat-vLLM**) for the latest group invite if the QR code expires.
2. **Discord**: Join our official server at [discord.gg/S5gQ4HBpp](https://discord.gg/S5gQ4HBpp) or scan the QR code.
3. **GitHub**: [Issues](https://github.com/1CatAI/1Cat-vLLM/issues) · [Pull Requests](https://github.com/1CatAI/1Cat-vLLM/pulls)

</td>
<td width="28%" align="center" valign="middle">
<img src="docs/assets/wechat-group-qr-10-20261209.jpg" alt="1Cat-vLLM WeChat Group 10 QR code" height="210"><br>
<sub><b>WeChat Group 10</b><br>add <code>YM_isi</code> if expired</sub>
</td>
<td width="28%" align="center" valign="middle">
<a href="https://discord.gg/S5gQ4HBpp"><img src="docs/assets/discord-community-qr.jpg" alt="1CatAI Official Discord QR code" height="210"></a><br>
<sub><a href="https://discord.gg/S5gQ4HBpp"><b>Discord Community</b></a><br><code>discord.gg/S5gQ4HBpp</code></sub>
</td>
</tr>
</table>

<a id="contributors"></a>

## 🤝 1Cat-LLM Contributors

<!-- 1CAT-CONTRIBUTORS:START -->
<p align="center"><b>44 community contributors</b> across <b>1,020</b> merged PRs directly in <code>1CatAI/1Cat-vLLM</code> (excluding upstream <code>vLLM</code> git history; auto-updated daily).</p>

<p align="center">
  <a href="https://github.com/yangzhuxinyzx" title="@yangzhuxinyzx (697 merged PRs)"><img src="https://avatars.githubusercontent.com/u/153831768?u=47d4cfb3ba8f5afe524eafa086da56eebe60b9f6&amp;v=4&amp;s=96" width="48" height="48" alt="@yangzhuxinyzx"></a>
  <a href="https://github.com/Peuqui" title="@Peuqui (105 merged PRs)"><img src="https://avatars.githubusercontent.com/u/43776522?u=469c60172f1a5fa8f6ad178dd458dfd29ba488a8&amp;v=4&amp;s=96" width="48" height="48" alt="@Peuqui"></a>
  <a href="https://github.com/Leonccaa" title="@Leonccaa (90 merged PRs)"><img src="https://avatars.githubusercontent.com/u/166551845?v=4&amp;s=96" width="48" height="48" alt="@Leonccaa"></a>
  <a href="https://github.com/ChainZeaxion" title="@ChainZeaxion (18 merged PRs)"><img src="https://avatars.githubusercontent.com/u/26239880?v=4&amp;s=96" width="48" height="48" alt="@ChainZeaxion"></a>
  <a href="https://github.com/ProprietaryLegal" title="@ProprietaryLegal (14 merged PRs)"><img src="https://avatars.githubusercontent.com/u/294919726?v=4&amp;s=96" width="48" height="48" alt="@ProprietaryLegal"></a>
  <a href="https://github.com/hdq66666" title="@hdq66666 (8 merged PRs)"><img src="https://avatars.githubusercontent.com/u/50898317?u=48f23b3d81ba52a4637fcad60b4284d5036778ce&amp;v=4&amp;s=96" width="48" height="48" alt="@hdq66666"></a>
  <a href="https://github.com/kkobold" title="@kkobold (6 merged PRs)"><img src="https://avatars.githubusercontent.com/u/1929003?v=4&amp;s=96" width="48" height="48" alt="@kkobold"></a>
  <a href="https://github.com/rivetphilbot" title="@rivetphilbot (6 merged PRs)"><img src="https://avatars.githubusercontent.com/u/266195206?u=b386cf37b60563f9d2134e9074418afafca7955a&amp;v=4&amp;s=96" width="48" height="48" alt="@rivetphilbot"></a>
  <a href="https://github.com/andrewleech" title="@andrewleech (5 merged PRs)"><img src="https://avatars.githubusercontent.com/u/3318786?u=bbb703de38f85c76b1316cdaee8d61c1646a2454&amp;v=4&amp;s=96" width="48" height="48" alt="@andrewleech"></a>
  <a href="https://github.com/kezboard233" title="@kezboard233 (4 merged PRs)"><img src="https://avatars.githubusercontent.com/u/165104426?v=4&amp;s=96" width="48" height="48" alt="@kezboard233"></a>
  <a href="https://github.com/Maxwell-Lyu" title="@Maxwell-Lyu (4 merged PRs)"><img src="https://avatars.githubusercontent.com/u/38371450?v=4&amp;s=96" width="48" height="48" alt="@Maxwell-Lyu"></a>
  <a href="https://github.com/areslp" title="@areslp (3 merged PRs)"><img src="https://avatars.githubusercontent.com/u/100579?v=4&amp;s=96" width="48" height="48" alt="@areslp"></a>
  <a href="https://github.com/carrey-feng" title="@carrey-feng (3 merged PRs)"><img src="https://avatars.githubusercontent.com/u/4393025?v=4&amp;s=96" width="48" height="48" alt="@carrey-feng"></a>
  <a href="https://github.com/Jozkah" title="@Jozkah (3 merged PRs)"><img src="https://avatars.githubusercontent.com/u/38704522?u=fcd458e4f8b626493972b9609b458295e42506a8&amp;v=4&amp;s=96" width="48" height="48" alt="@Jozkah"></a>
  <a href="https://github.com/squibloads" title="@squibloads (3 merged PRs)"><img src="https://avatars.githubusercontent.com/u/260797940?v=4&amp;s=96" width="48" height="48" alt="@squibloads"></a>
  <a href="https://github.com/wfhe" title="@wfhe (3 merged PRs)"><img src="https://avatars.githubusercontent.com/u/20122100?v=4&amp;s=96" width="48" height="48" alt="@wfhe"></a>
  <a href="https://github.com/05yuki" title="@05yuki (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/102198475?v=4&amp;s=96" width="48" height="48" alt="@05yuki"></a>
  <a href="https://github.com/cookys" title="@cookys (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/2537196?v=4&amp;s=96" width="48" height="48" alt="@cookys"></a>
  <a href="https://github.com/dg1kjd" title="@dg1kjd (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/475521?v=4&amp;s=96" width="48" height="48" alt="@dg1kjd"></a>
  <a href="https://github.com/lwh9346" title="@lwh9346 (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/58882256?u=f87fe9f5d816bb196471998625412bd6055036ef&amp;v=4&amp;s=96" width="48" height="48" alt="@lwh9346"></a>
  <a href="https://github.com/TCat2003" title="@TCat2003 (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/117812519?u=e72fb0b608e753a01b83c1e0f96ebb2760ffe27f&amp;v=4&amp;s=96" width="48" height="48" alt="@TCat2003"></a>
  <a href="https://github.com/Th-Underscore" title="@Th-Underscore (2 merged PRs)"><img src="https://avatars.githubusercontent.com/u/47636331?v=4&amp;s=96" width="48" height="48" alt="@Th-Underscore"></a>
  <a href="https://github.com/113636xfh" title="@113636xfh (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/67435618?u=d03f023c7b534e514f2e8e4b24097c7b8bcb494a&amp;v=4&amp;s=96" width="48" height="48" alt="@113636xfh"></a>
  <a href="https://github.com/1402366912" title="@1402366912 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/63325221?v=4&amp;s=96" width="48" height="48" alt="@1402366912"></a>
  <a href="https://github.com/b89703001" title="@b89703001 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/267065931?v=4&amp;s=96" width="48" height="48" alt="@b89703001"></a>
  <a href="https://github.com/dnv2003" title="@dnv2003 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/166930753?v=4&amp;s=96" width="48" height="48" alt="@dnv2003"></a>
  <a href="https://github.com/elight" title="@elight (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/10112?u=8277ce8b57fd0523956584b182fa250f1af671be&amp;v=4&amp;s=96" width="48" height="48" alt="@elight"></a>
  <a href="https://github.com/fiesh" title="@fiesh (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/626877?v=4&amp;s=96" width="48" height="48" alt="@fiesh"></a>
  <a href="https://github.com/ga-it" title="@ga-it (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/42608074?v=4&amp;s=96" width="48" height="48" alt="@ga-it"></a>
  <a href="https://github.com/Hange777" title="@Hange777 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/109723512?u=75a35946b9f28820e9d6c9b64d175038c0e1e874&amp;v=4&amp;s=96" width="48" height="48" alt="@Hange777"></a>
  <a href="https://github.com/jcborro" title="@jcborro (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/913143?v=4&amp;s=96" width="48" height="48" alt="@jcborro"></a>
  <a href="https://github.com/Kyliroco" title="@Kyliroco (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/35237015?u=206435560c71ee60b9f38f40f40fd5e81bb45ac0&amp;v=4&amp;s=96" width="48" height="48" alt="@Kyliroco"></a>
  <a href="https://github.com/MacroModel" title="@MacroModel (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/33865334?u=013c9df089bd90016ef269342f8073419f36f9a0&amp;v=4&amp;s=96" width="48" height="48" alt="@MacroModel"></a>
  <a href="https://github.com/Mermiges" title="@Mermiges (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/113154996?v=4&amp;s=96" width="48" height="48" alt="@Mermiges"></a>
  <a href="https://github.com/minhtcai" title="@minhtcai (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/38054203?u=299e73dba564153e37d7a7d3d59b7904efca35bd&amp;v=4&amp;s=96" width="48" height="48" alt="@minhtcai"></a>
  <a href="https://github.com/ngadminq" title="@ngadminq (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/42403520?u=be779ee47a158dc72906d0ca2313d6d760abbc15&amp;v=4&amp;s=96" width="48" height="48" alt="@ngadminq"></a>
  <a href="https://github.com/Oaklight" title="@Oaklight (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/13076552?u=6df665ceb710ef69f5f337212f7b706e56dac24e&amp;v=4&amp;s=96" width="48" height="48" alt="@Oaklight"></a>
  <a href="https://github.com/pensandoz" title="@pensandoz (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/34224736?v=4&amp;s=96" width="48" height="48" alt="@pensandoz"></a>
  <a href="https://github.com/publee" title="@publee (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/6606847?v=4&amp;s=96" width="48" height="48" alt="@publee"></a>
  <a href="https://github.com/SabaTech-dev" title="@SabaTech-dev (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/55234541?u=27f74449cc205f3df8b88f5b1911e2b49a9453ff&amp;v=4&amp;s=96" width="48" height="48" alt="@SabaTech-dev"></a>
  <a href="https://github.com/That80-20" title="@That80-20 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/299735198?v=4&amp;s=96" width="48" height="48" alt="@That80-20"></a>
  <a href="https://github.com/theminor-claw" title="@theminor-claw (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/265420979?v=4&amp;s=96" width="48" height="48" alt="@theminor-claw"></a>
  <a href="https://github.com/trademark789" title="@trademark789 (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/109932380?u=4e326a1e55e8dcca74bdb46d6f30f76a720f0b4a&amp;v=4&amp;s=96" width="48" height="48" alt="@trademark789"></a>
  <a href="https://github.com/zhaochengggg" title="@zhaochengggg (1 merged PR)"><img src="https://avatars.githubusercontent.com/u/87113558?u=673f0000c19f6e2ad51f0668a9762fd5c5ae07f2&amp;v=4&amp;s=96" width="48" height="48" alt="@zhaochengggg"></a>
</p>

<details>
<summary><b>View all 44 contributors and merged PR counts</b></summary>

| Contributor | Merged PRs | Contributor | Merged PRs |
| --- | ---: | --- | ---: |
| [@yangzhuxinyzx](https://github.com/yangzhuxinyzx) | [697](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Ayangzhuxinyzx) | [@113636xfh](https://github.com/113636xfh) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3A113636xfh) |
| [@Peuqui](https://github.com/Peuqui) | [105](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3APeuqui) | [@1402366912](https://github.com/1402366912) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3A1402366912) |
| [@Leonccaa](https://github.com/Leonccaa) | [90](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3ALeonccaa) | [@b89703001](https://github.com/b89703001) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Ab89703001) |
| [@ChainZeaxion](https://github.com/ChainZeaxion) | [18](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AChainZeaxion) | [@dnv2003](https://github.com/dnv2003) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Adnv2003) |
| [@ProprietaryLegal](https://github.com/ProprietaryLegal) | [14](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AProprietaryLegal) | [@elight](https://github.com/elight) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Aelight) |
| [@hdq66666](https://github.com/hdq66666) | [8](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Ahdq66666) | [@fiesh](https://github.com/fiesh) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Afiesh) |
| [@kkobold](https://github.com/kkobold) | [6](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Akkobold) | [@ga-it](https://github.com/ga-it) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Aga-it) |
| [@rivetphilbot](https://github.com/rivetphilbot) | [6](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Arivetphilbot) | [@Hange777](https://github.com/Hange777) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AHange777) |
| [@andrewleech](https://github.com/andrewleech) | [5](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Aandrewleech) | [@jcborro](https://github.com/jcborro) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Ajcborro) |
| [@kezboard233](https://github.com/kezboard233) | [4](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Akezboard233) | [@Kyliroco](https://github.com/Kyliroco) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AKyliroco) |
| [@Maxwell-Lyu](https://github.com/Maxwell-Lyu) | [4](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AMaxwell-Lyu) | [@MacroModel](https://github.com/MacroModel) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AMacroModel) |
| [@areslp](https://github.com/areslp) | [3](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Aareslp) | [@Mermiges](https://github.com/Mermiges) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AMermiges) |
| [@carrey-feng](https://github.com/carrey-feng) | [3](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Acarrey-feng) | [@minhtcai](https://github.com/minhtcai) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Aminhtcai) |
| [@Jozkah](https://github.com/Jozkah) | [3](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AJozkah) | [@ngadminq](https://github.com/ngadminq) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Angadminq) |
| [@squibloads](https://github.com/squibloads) | [3](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Asquibloads) | [@Oaklight](https://github.com/Oaklight) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AOaklight) |
| [@wfhe](https://github.com/wfhe) | [3](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Awfhe) | [@pensandoz](https://github.com/pensandoz) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Apensandoz) |
| [@05yuki](https://github.com/05yuki) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3A05yuki) | [@publee](https://github.com/publee) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Apublee) |
| [@cookys](https://github.com/cookys) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Acookys) | [@SabaTech-dev](https://github.com/SabaTech-dev) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3ASabaTech-dev) |
| [@dg1kjd](https://github.com/dg1kjd) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Adg1kjd) | [@That80-20](https://github.com/That80-20) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3AThat80-20) |
| [@lwh9346](https://github.com/lwh9346) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Alwh9346) | [@theminor-claw](https://github.com/theminor-claw) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Atheminor-claw) |
| [@TCat2003](https://github.com/TCat2003) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3ATCat2003) | [@trademark789](https://github.com/trademark789) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Atrademark789) |
| [@Th-Underscore](https://github.com/Th-Underscore) | [2](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3ATh-Underscore) | [@zhaochengggg](https://github.com/zhaochengggg) | [1](https://github.com/1CatAI/1Cat-vLLM/pulls?q=is%3Apr+is%3Amerged+author%3Azhaochengggg) |

</details>
<!-- 1CAT-CONTRIBUTORS:END -->

<a id="tldr"></a>

## 📌 TL;DR

**1Cat-LLM (formerly 1Cat-vLLM)** is a vLLM engineering fork that treats **NVIDIA Volta / SM70 / Tesla V100** as a first-class optimization target. It rebuilds Attention, MoE, quantization, speculative decoding and the serving runtime for Volta, so that 2017 hardware runs 2026 models at production speed — not just "it starts".

**Latest: [v1.6.0](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0) (2026-12-04) — Qwen4-35B-A3B-NVFP4, full-stack on V100.**

| **568.1 tok/s** | **1,042 tok/s** | **20,662 tok/s** | **1.65 M tokens** |
| :---: | :---: | :---: | :---: |
| Single-request decode<br>Qwen4-35B + DFlash2-7 · 4×V100-16GB | 8-concurrent steady peak<br>native MTP4 · 4×V100-32GB | TP4 8K prefill (GPU)<br>3.04× over TP1 | GPU KV capacity<br>1.58× of a 1M context |

- **Zero-config serving.** A bare `vllm serve` on Qwen4-35B-A3B-NVFP4 applies all 17 SM70 production optimizations: unlimited images, prefix caching, auto tool calling, reasoning parsing, MTP4 and 8 concurrent sequences.
- **Lossless by policy.** Every fast path is promoted only after correctness gates. v1.6.0 passes all-length Needle, 4-image vision, tool calling and thinking-mode checks on the published wheel.
- **Broad model coverage.** Qwen4 · Qwen3.8 27B / Flash-Next · Qwen3.6 · DeepSeek-V4 / V4.1-Flash · GLM-5.3 · Inkling 2 · GGUF checkpoints · NVFP4 / FP8 / AWQ / MXFP4.
- **Every topology.** Single-card TP1 through TP4 on 16GB or 32GB V100s, up to 16-GPU PP4×TP4 multi-node for DeepSeek-V4.1.
- **Ships as a product.** Prebuilt CUDA 12.8 wheel (21 SM70 `.so` + 110 cubins), Docker bundle, 1Cat Studio runtime, OpenAI- and Anthropic-compatible APIs.

<a id="hardware-speed"></a>

## 🖥️ What Hardware Runs How Fast

**Qwen4-35B-A3B-NVFP4 · 1Cat-vLLM 1.6.0 · measured with the published wheel, no manual tuning.** Speeds are output tokens per second; multi-user columns show the total and, where measured, the speed each user sees.

| Machine | Total VRAM | Mode | 1 user | 4 users | 8 users | Read an 8K prompt | Best for |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1× V100-SXM2 32GB | 32 GB | MTP4 + RAM-PLE | 98 tok/s | — | — | 1.21 s | Personal development, single-card instance |
| 2× V100-SXM2 32GB | 64 GB | MTP4 + RAM-PLE | 160 tok/s | — | — | 0.71 s | Small team, or one 4-GPU box split into two instances |
| 4× V100-SXM2 16GB · NVLink | 64 GB | DFlash2-7 | **568 tok/s** | 794 total · 198 each ¹ | 990 total · 146 each | — | Coding and agents, best price-performance |
| 4× V100-SXM2 32GB · NVLink | 128 GB | MTP4 (1M context) | 315 tok/s (code 368 · math 392) | 711 total · 178 each | **1,042 total · 130 each** | **0.40 s** | Teams, long documents, 1M context, 1.65M KV tokens |

<sub>MTP4 multi-user figures are steady-state peaks; DFlash2-7 figures are end-to-end on a coding load. "—" means not measured in the 1.6.0 report. ¹ In the [Day 0 demo](#demo), a 4-way agent workload on 4× V100-16GB capped at 185 W per card peaked above **1,100 tok/s** total. The 4×32GB machine can also run the DFlash2-7 recipe. Full data: [1.6.0 report](http://156.226.174.161:48152/1.6.0/).</sub>

<a id="demo"></a>

## 🎬 Demo

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1yQk4z6Evw/"><img src="docs/assets/demo/bilibili-BV1yQk4z6Evw-qwen4-day0.jpg" alt="Day 0 support: Qwen4 on V100, 4-way concurrency above 1100 tok/s" width="100%"></a><br>
<b>Day 0 support · Qwen4 adapted on V100 on launch day</b><br>
<sub>4× V100-16GB · 185 W per card · single request 500+ tok/s · 4-way agent peak 1,100+ tok/s · ▶ Bilibili 5:41</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1J4khz5EQd/"><img src="docs/assets/demo/bilibili-BV1J4khz5EQd-s4n-qwen4.jpg" alt="Qwen4 on the 1Cat S4N four-GPU liquid-cooled V100 workstation, 568 tok/s" width="100%"></a><br>
<b>Qwen4 on 1Cat S4N · four-GPU liquid-cooled V100 workstation</b><br>
<sub>Single request 568.1 tok/s · 8 users 1,042 tok/s · 629 W full load at 49–51 °C · ▶ Bilibili 3:01</sub>
</td>
</tr>
</table>

In the recordings, Qwen4-35B-A3B writes playable Agar.io-style and Snake games live and calls tools to inspect the local machine. One agent round showed about **0.2 s to first token** and a single tool call took **21 ms**. The 1Cat S4N runs from a standard 220 V office outlet.

<a id="deepseek-rack"></a>

## 🗄️ DeepSeek-V4.1-Flash · Single-Rack Solution (4 Nodes · 16× V100)

One 18U rack holds four Dell PowerEdge C4140 nodes: 16× V100-SXM2 32GB (512 GB HBM2) over 56G InfiniBand. It serves **original-precision DeepSeek-V4.1-Flash**, loading the official FP8 + MXFP4 weights directly with no re-quantization, using 1Cat-vLLM PP4×TP4 + DCP=4 + DSpark5.

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U rack with four Dell C4140 nodes and 56G InfiniBand for DeepSeek-V4.1-Flash" width="720"></a><br>
  <sub>Rack front, rear, four C4140 nodes and 56G InfiniBand cabling · ▶ <a href="https://www.bilibili.com/video/BV1btkrzWE1h/">Rack walkthrough on Bilibili (1:02)</a></sub>
</p>

| Concurrent users | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speed per user (tok/s) | **226** | 138 | ~100 | 69 | 45 | 27 |
| Total output (tok/s) | 226 | 593 | 779–871 | 1,129 | 1,368 | **1,707–1,809** |

- **Capacity:** up to 64 concurrent streams, with 8 users at about 100 tok/s each. Sized for **500–800 clients** on production agent and coding workloads (96% prefix-cache hit, 1,301 tok/s peak streaming output).
- **Long context:** native 1M context and 4.38M KV tokens. 8K TTFT 1.76 s, 128K 20.6 s; decode stays at 21–25 ms per round up to 512K; needle retrieval 7/7 from 1K to 512K.
- **Serving:** OpenAI `/v1/chat/completions` and `/v1/responses`. A shared 4K system prompt hits the prefix cache 99.16% of the time (156 ms average). Tool calling and thinking mode pass 8/8; 16-way concurrent structured output has zero errors; vision has no image limit.
- **Deployment:** 600×1200×950 mm rack on casters, about 5.3 kW typical (6.6 kW peak) on 220 V single-phase power. Delivered pre-installed and pre-cabled after a 48-hour burn-in.

<sub>Measured on one 16-GPU pool at stock GPU clocks. Engineering details: [DeepSeek-V4 on V100](#deepseek-v4).</sub>

<a id="news"></a>

## 🔥 News

- **[2026-12-04] v1.6.0 released** — Qwen4-35B-A3B-NVFP4 full-stack SM70 adaptation: Decode Wave 1–4, Prefill Roofline and DFlash2-7 merged in one release; Flash-V100 D=128 register-resident PV accumulator (+12.7%–19.0% paged prefill); 24 commits from 4 developers. [Release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0) · [Report](http://156.226.174.161:48152/1.6.0/) · [Details below](#qwen4)
- **v1.5.5** — Zero-config MTP4 and auto tool calling, new Inkling 2 Mini; 43 PRs. [Report](http://156.226.174.161:48152/1.5.5/)
- **v1.5.4** — Flash-Next host KV + DCP2 + MTP5 by default, native FP8 / W8A16 fast paths; 61 PRs. [Report](http://156.226.174.161:48152/1.5.4/)
- **[2026-11-14] v1.5.3 released** — Qwen3.8-27B DFlash2 / MTP4 and Flash-Next MTP4 release profiles. [Release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Report](http://156.226.174.161:48152/1.5.3/)
- **1Cat-vLLM → 1Cat-LLM** — broader model and runtime support plus new [GGUF support](#gguf-support). Repository links, release filenames and install commands keep their current names during the transition.

<details>
<summary><b>📑 Table of Contents</b></summary>

- [What hardware runs how fast](#hardware-speed) · [Demo videos](#demo) · [DeepSeek-V4.1-Flash single-rack solution](#deepseek-rack)
- [v1.6.0 · Qwen4-35B-A3B-NVFP4 on V100](#qwen4)
    - [What's new in 1.6.0](#whats-new-160) · [Concurrency C1–C8](#qwen4-concurrency) · [TP1 / TP2 / TP4 scaling](#qwen4-tp) · [Adaptation and lossless gates](#qwen4-adapt)
- [Quick Start](#quick-start)
- [About the Project](#about)
- [Performance and v1.5.3 benchmarks](#perf-153)
- [Real model benchmarks](#real-model-benchmarks) · [Dataset / quality × throughput](#quality-benchmarks)
- [FlashAttention-V100](#flashattention-v100) · [DFlash2 on SM70](#dflash2-sm70)
- [GGUF](#gguf-support) · [DeepSeek-V4 on V100](#deepseek-v4)
- [Installation](#installation) · [Launch recipes](#launch-recipes) · [Build from source](#build-from-source)
- [Benchmarking policy](#benchmarking-policy) · [Acknowledgements](#acknowledgements)

</details>

---

<a id="qwen4"></a>

# 🐱 v1.6.0 · Qwen4-35B-A3B-NVFP4 on V100

**Qwen4-35B-A3B-NVFP4 runs end to end on Volta with custom SM70 kernels and 100% lossless validation.** The hybrid architecture — 30 GDN linear-attention layers, 10 QSA full-attention layers, 256-choose-8 sparse NVFP4 MoE, 4-stream HyperConnection, RAM-resident PLE, a vision tower and MTP4 / DFlash2 drafting — is covered on TP1, TP2 and TP4.

**Test setup.** 4× Tesla V100-SXM2-32GB (NVLink) for native MTP4, 4× Tesla V100-SXM2-16GB for DFlash2-7 (block = 8), CUDA 12.8, Python 3.12, published wheel `1cat_vllm-1.6.0+cu128` built from [`d02a050666`](https://github.com/1CatAI/1Cat-vLLM/pull/1707). [Full 1.6.0 report](http://156.226.174.161:48152/1.6.0/)

<a id="whats-new-160"></a>

## What's New in 1.6.0 (v1.5.5b → v1.6.0)

| Area | Change | PRs |
| --- | --- | --- |
| **Qwen4-35B Decode Wave 1–4** | Sharded HC4 LL AllReduce + Combine + Norm for H=2048; single-pass skinny NVFP4 MoE W13 + SiLU and 4-N-tile W2 (~89% of V100 HBM bandwidth); Tensor Core FP16 QSA (13.7×); K=128 QPN8 projections and 16/32-warp top-8 routing | [#1701](https://github.com/1CatAI/1Cat-vLLM/pull/1701) · [#1704](https://github.com/1CatAI/1Cat-vLLM/pull/1704) |
| **Qwen4-35B Prefill Roofline** | Atomic-free MoE prefill with fused shared-expert gating written straight into RS IPC; all-4-stream fused HC with async NVLink AG/RS P2P overlap; native SM70 HMMA D=256 QSA sparse Page4 with an SMEM hash planner | [#1705](https://github.com/1CatAI/1Cat-vLLM/pull/1705) |
| **DFlash2-7 (4×16GB, full concurrency)** | Single-warp sync-free `__stcs` GDN delta-rule kernel, y2-free FP32 shared-expert accumulation and PASS_ITERS SPLITK=4 MoE; C=8 round time −52.4% | [#1707](https://github.com/1CatAI/1Cat-vLLM/pull/1707) |
| **Flash-V100 D=128** | P×V accumulator stays in WMMA registers across the K loop, removing the per-block `sO` shared-memory round trip; `__launch_bounds__` relaxed to lift the 64-register cap. 20/20 cases bit-identical, dense prefill +6.4%–7.4%, paged prefill +12.7%–19.0% | [#1700](https://github.com/1CatAI/1Cat-vLLM/pull/1700) |
| **Lossless fixes** | Shared-expert gating for M=65..256 prefill; multi-image loss in the native multimodal tokenizer; compile cache keyed by source hash; DFlash context-bound guard; Mamba empty-batch cleanup; sliding-window prefix admission; Qwen4Exp graph-capture guard | [#1707](https://github.com/1CatAI/1Cat-vLLM/pull/1707) · [#1689](https://github.com/1CatAI/1Cat-vLLM/pull/1689) · [#1692](https://github.com/1CatAI/1Cat-vLLM/pull/1692)–[#1699](https://github.com/1CatAI/1Cat-vLLM/pull/1699) |
| **DeepSeek-V4.1 / Flash-Next / 27B** | DeepSeek-V4.1 PP4×TP4 pipelined decode, dynamic DSpark and PP structured-output drafts; upstream SM70 lossless merge (DSpine / DFlash2 / GDN-16, GPU suffix, VMM KV); INT8 KV scale guard; Flash-Next dynamic MTP5 (EntMTP-Async); 27B stall cap and hot-KV guard | [#1684](https://github.com/1CatAI/1Cat-vLLM/pull/1684)–[#1691](https://github.com/1CatAI/1Cat-vLLM/pull/1691) |
| **Community fixes** | KV offload, logprobs, KV page sizing and Triton split-K fixes from @Leonccaa and @05yuki | [#1645](https://github.com/1CatAI/1Cat-vLLM/pull/1645) · [#1649](https://github.com/1CatAI/1Cat-vLLM/pull/1649) · [#1692](https://github.com/1CatAI/1Cat-vLLM/pull/1692)–[#1699](https://github.com/1CatAI/1Cat-vLLM/pull/1699) |

<a id="qwen4-concurrency"></a>

## Concurrency Scaling (C=1 · C=2 · C=4 · C=8)

Two production deployments: **native MTP4 on 4×V100-32GB** (no draft weights, 1M context) and **DFlash2-7 on 4×V100-16GB** (block = 8, lowest latency). Throughput is aggregate tok/s. MTP4 figures are 512-token end-to-end wall time including prefill and queuing, with steady-state peak in parentheses.

| Deployment | Concurrency | Time per round | Aggregate tok/s | Per request tok/s | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| 4×32GB · MTP4 | C=1 | 7.96 ms | **314.9** | 314.9 | Zero-config wheel; Math 392.0 / Code 367.7 |
| 4×32GB · MTP4 | C=2 | 9.69 ms | 474.7 (503) | 237.3 (252) | 512t end to end |
| 4×32GB · MTP4 | C=4 | 11.92 ms | 650.8 (711) | 162.7 (178) | 512t end to end |
| 4×32GB · MTP4 | C=8 | 15.75 ms | 884.8 (**1,041.9**) | 110.6 (130.2) | 512t end to end |
| 4×16GB · DFlash2-7 | C=1 | 9.29 ms | **568.1** (T=1: 503.9) | 568.1 | merge_sort AL 6.10; GSM8K 459.2 |
| 4×16GB · DFlash2-7 | C=2 | 11.62 ms | 629.5 | 314.7 | End to end |
| 4×16GB · DFlash2-7 | C=4 | 16.37 ms | 793.7 | 198.4 | End to end |
| 4×16GB · DFlash2-7 | C=8 | 24.13 ms | **990.2** (T=1: 883.9) | 146.3 | B-Tree coding load |

Temperature 0 unless marked T=1.

<a id="qwen4-tp"></a>

## TP1 / TP2 / TP4 Scaling

A single 32GB V100 runs Qwen4-35B-A3B-NVFP4 on its own with RAM-PLE. Greedy first tokens are verbatim identical across all topologies for S = 4096..32768.

| Topology | Prefill 8K real prose | Prefill 8K synthetic | Prefill 32K synthetic | Decode C=1 (MTP4) | Scaling |
| --- | ---: | ---: | ---: | ---: | --- |
| TP1 · 1×V100 | 6,790 tok/s | 6,699 tok/s | 5,964 tok/s | 98.4 tok/s | baseline |
| TP2 · 2×V100 | 11,611 tok/s | 11,443 tok/s | 10,446 tok/s | 159.7 tok/s | prefill 1.71×, decode 1.62× |
| TP4 · 4×V100 | **20,662 tok/s** | 20,125 tok/s | 17,469 tok/s | **314.9 tok/s** (DFlash2-7: 568.1) | prefill 3.04×, decode 3.20× |

TP4 8K real-prose prefill takes 396.5 ms on GPU. Through the published wheel's API with a cold cache, a 7,685-token prompt reaches **480.5 ms TTFT / 15,995 tok/s** end to end, including HTTP, tokenization and scheduling.

<a id="qwen4-adapt"></a>

## Adaptation and Lossless Gates

| Kernel microbenchmark | v1.6.0 latency | Speedup |
| --- | ---: | ---: |
| Skinny NVFP4 MoE W2 (nt4, M=40) | 42.3 μs | 2.54× (~89% HBM roofline) |
| Tensor Core FP16 QSA (M=40) | 32.7 μs | 13.7× |
| Bounded target head (H=2048, M=5) | 157.9 μs | 2.08× |
| Grouped MTP Q8_0 MoE (M=40) | 328.8 μs | 1.75× |
| Router (M=40) | 11.5 μs | 2.31× |
| QPN8 out_proj | 12.46 μs | 1.43× |
| GDN verify (C=1, HV=8) | 9.01 μs | 1.21× · max_diff 0.0 |

**Model and runtime support.** `Qwen4MoeForCausalLM` and `Qwen4MoeForConditionalGeneration` are registered; a Jinja-free native Python `apply_chat_template` passes multi-image OpenAI content through intact; FP8 PLE stays resident in 6 GiB of host RAM with no paging; 32GB and 16GB cards are admitted automatically; the balanced draft vocabulary `qwen4_bpe_special` (147,456 IDs) trims the draft LM head by 40.6% while target verification stays lossless.

**Published-wheel acceptance.**

- ✅ All-length Needle (prompt tokens 67..11,399, focus on 191 / 256 / 464): 100% hit
- ✅ 4-image concurrent vision with zero-config `image=unlimited`: Red / Blue / Green / Yellow exact
- ✅ Zero-config auto tool calling: `get_weather({"city":"Tokyo"})` triggered correctly
- ✅ Thinking mode, streaming and non-streaming: 1192 / 579 computed correctly, no tag leakage
- ✅ Three new DFlash2 kernels, GPU unit tests: GDN 0.00000 · shared ≤ 0.00391 · MoE ≤ 0.00626
- ✅ 21/21 SM70 `.so` extensions and 110 `sm_70` cubins verified with `tools/check_sm70_release_artifact.py` and `cuobjdump`

<a id="quick-start"></a>

# ⚡ Quick Start

Requires Linux x86_64, CPython 3.12, an NVIDIA driver compatible with CUDA 12.8, and V100 GPUs. See [Installation](#installation) for toolchain, GLIBC and Docker details.

```bash
# 1. Install the v1.6.0 wheel
release_base=https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.0
wheel=1cat_vllm-1.6.0+cu128-cp312-cp312-linux_x86_64.whl
curl -fL -o "$wheel" "$release_base/1cat_vllm-1.6.0%2Bcu128-cp312-cp312-linux_x86_64.whl"
echo "6af70acb14a57367aa555f87ae22efcc6f6732420f50eed4b7690c1a954363be  $wheel" | sha256sum -c -
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python "./$wheel"
source .venv/bin/activate

# 2. Serve Qwen4-35B-A3B-NVFP4 with zero configuration
#    (unlimited images + prefix cache + tool calling + reasoning parser + MTP4 + 8 concurrent)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
vllm serve /models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code

# 3. Call the OpenAI-compatible API
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello from V100!"}]}'
```

Prefer Docker? `tar -xzf 1cat-vllm-1.6.0-docker.tar.gz && docker build -t 1cat/vllm-v100:1.6.0 1cat-vllm-1.6.0-docker`, then run with `-e MODEL=qwen4-35b`. Explicit production flags, DFlash2-7 and all presets are in [Launch recipes](#launch-recipes).

---

<a id="about"></a>

# 🧠 About the Project

> **1Cat-vLLM is becoming 1Cat-LLM.**
>
> **Broader support. More efficient kernels. More models to choose from.**

We started by making modern models fast on V100. The next chapter carries that work further: broader model and runtime support, more efficient execution, and more choice in how models are packaged and quantized.

New **[GGUF support](#gguf-support)** brings a wider choice of community-quantized checkpoints for supported architectures, with more options for model size, memory use and quality. The new name reflects that direction, with Volta engineering at its foundation.

**The rename is planned.** Repository links, release filenames and installation commands below retain their current names during the transition.

> Tesla V100 was released in 2017.
>
> Its Tensor Cores did not suddenly become useless.
>
> **The software stack simply stopped being optimized seriously for SM70.**

1Cat-LLM grows out of 1Cat-vLLM, a vLLM engineering fork that treats **NVIDIA Volta / SM70 / Tesla V100** as a first-class optimization target.

We are not satisfied with:

> “The latest model can start on V100.”

Our goal is:

> **Make modern models actually run fast on V100.**

<a id="perf-153"></a>

# 📈 Previous Release · v1.5.3 Demo and Benchmarks

**892 aggregate tok/s measured at 8K with eight concurrent requests** using Qwen3.8-27B NVFP4 with native MTP4. The v1.5.3 tests use **4× V100-SXM2 32GB** (NVLink, TP4) at 877 MHz memory and a 300 W limit. [v1.5.3 benchmark report](http://156.226.174.161:48152/1.5.3/)

| v1.5.3 workload · temperature 0 | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | --- | --- | --- |
| 8K · C8 · measured aggregate tok/s | 479 | 892 | 408 |
| 8K · C8 · estimated aggregate tok/s at 70% draft acceptance | 1,120 | 1,072 | 584 |
| 64K · C4 · measured ms per decode step | 32.68 | 24.20 | 34.03 |
| HumanEval · C1 · measured tok/s | 545 | 370 | 276 |

HumanEval uses 20 prompts with natural stopping. C1, C4 and C8 denote one, four and eight concurrent requests.

The Bilibili walkthrough shows the earlier **v1.5.2** release. [Watch the demo](https://www.bilibili.com/video/BV1ouWy67Esz/)

The published wheel and Git tag resolve to [`cb97f379b`](https://github.com/1CatAI/1Cat-vLLM/commit/cb97f379b67eb9f5703709db961d9dabcdecbcff). See the [English release notes](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.3/RELEASE_NOTES.en.md), [中文发布说明](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.3/RELEASE_NOTES.zh-CN.md), and [release PR index](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.3/PR_INDEX.md).

---

# 📊 Performance First

SM70 Flash-V100 resolves `--kv-cache-dtype fp8` to E4M3; the 27B release profile explicitly selects `fp8_e4m3`. DFlash2 verification retains FP32 attention state and FP32 logits on its admitted paths.

Keep the Python package and Flash-V100 extension from the same build. The original E4M3 repair requires precision revision 4; current multi-head and request-major routes require newer native capabilities. See [the precision contract](docs/design/sm70_dflash2_fp32_defaults.md) and [concurrent long-context validation](docs/design/sm70_dflash2_long_batch_20260927.md).
Historical E5M2/FP16-partial performance results below keep their original
configuration and are not speed claims for these precision defaults.

## v1.5.3 · Published-wheel Decode

**Hardware and build.** The release used 4× V100-SXM2 32GB (NVLink, TP4), 62 GB reported host RAM, ECC on, 877 MHz memory, up to 1530 MHz core, and a 300 W limit. The wheel is built from `cb97f379b` for CUDA 12.8. The three profiles use FP16 compute, up to eight scheduled sequences, a 4096-token prefill budget, and a 262144-token service limit. The 27B runs use the **Unsloth** NVFP4 checkpoint. Flash-Next uses NVFP4 with FP16 attention KV and host-backed FP8 E4M3 QSA history. See the launch profiles below for the KV and draft settings. The report identifies the 27B target family and pins the DFlash2 draft in the launch recipe. It does not publish the exact evaluated target revisions, synthetic prompt IDs, run repetitions, output cap, or complete non-greedy sampling settings. [Release notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Detailed benchmark report](http://156.226.174.161:48152/1.5.3/#data)

**Measured synthetic decode.** Cells show **ms per engine step / reported aggregate tok/s** at temperature 0. This workload uses synthetic filler and a short question. Timings cover the decode window where all requests are generating and exclude prefill. Aggregate throughput is copied from the report's measured column. Its per-request column is a separate measurement and multiplying it by concurrency can give a different total. The report does not give raw event logs to reconcile those windows.

| Input | Concurrent requests | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | --- | --- | --- | --- |
| 8K | 1 | 13.87 / 243 | 12.99 / 229 | 16.93 / 141 |
| 8K | 2 | 17.33 / 338 | 15.23 / 329 | 25.92 / 180 |
| 8K | 4 | 23.80 / 461 | 18.93 / 561 | 32.13 / 228 |
| 8K | 8 | 42.23 / 479 | 28.39 / 892 | 51.90 / 408 |
| 64K | 1 | 16.08 / 204 | 14.72 / 204 | 17.76 / 136 |
| 64K | 2 | 21.68 / 264 | 17.70 / 315 | 27.85 / 181 |
| 64K | 4 | 32.68 / 304 | 24.20 / 552 | 34.03 / 265 |
| 64K | 8 | 59.76 / 322 | 38.61 / 720 | — |

**Normalized estimates at 70% draft acceptance.** Cells show **per-request / aggregate tok/s** (C1 shows one value). The report divides 5.9 emitted tokens per DFlash2 q7 step or 3.8 per MTP4 step by measured step time, rounds the per-request rate, and multiplies by concurrency. These estimates assume the same acceptance across workloads and exclude prefill. A dash denotes a missing measurement. The report has no 64K temperature-1.0 rows or Flash-Next 64K C8 rows.

| Input | Profile | Temperature | C1 | C2 | C4 | C8 |
| --- | --- | --- | --- | --- | --- | --- |
| 8K | 27B DFlash2 | 0 | 426 | 340 / 680 | 248 / 992 | 140 / 1120 |
| 8K | 27B DFlash2 | 0.6 | 403 | 325 / 650 | 241 / 964 | 138 / 1104 |
| 8K | 27B DFlash2 | 1 | 401 | 324 / 648 | 241 / 964 | 138 / 1104 |
| 8K | 27B MTP4 | 0 | 293 | 250 / 500 | 201 / 804 | 134 / 1072 |
| 8K | 27B MTP4 | 0.6 | 242 | 212 / 424 | 175 / 700 | 120 / 960 |
| 8K | 27B MTP4 | 1 | 243 | 212 / 424 | 175 / 700 | 122 / 976 |
| 8K | Flash-Next MTP4 | 0 | 224 | 147 / 294 | 118 / 472 | 73 / 584 |
| 8K | Flash-Next MTP4 | 0.6 | 186 | 133 / 266 | 111 / 444 | 75 / 600 |
| 8K | Flash-Next MTP4 | 1 | 186 | 133 / 266 | 112 / 448 | 72 / 576 |
| 64K | 27B DFlash2 | 0 | 367 | 272 / 544 | 181 / 724 | 99 / 792 |
| 64K | 27B DFlash2 | 0.6 | 350 | 262 / 524 | 178 / 712 | 98 / 784 |
| 64K | 27B MTP4 | 0 | 258 | 215 / 430 | 157 / 628 | 98 / 784 |
| 64K | 27B MTP4 | 0.6 | 221 | 189 / 378 | 146 / 584 | 94 / 752 |
| 64K | Flash-Next MTP4 | 0 | 214 | 136 / 272 | 112 / 448 | — |
| 64K | Flash-Next MTP4 | 0.6 | 180 | 127 / 254 | 103 / 412 | — |

Stock-clock v1.5.3 timings and the previous release's elevated-clock results use different hardware settings. The full report contains measured per-request rates, p90 step times, emitted tokens per step and TTFT for each available row. [Release notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Detailed benchmark report](http://156.226.174.161:48152/1.5.3/#data)

## Long-Context Attention: 17.92 → 47.1 → ≈60.8 → ≈71 TFLOP/s

| Stage | Evidence | Useful causal Attention compute | Notes |
|---|---|---:|---|
| Previous production path | v1.2.2-era baseline | **17.92 TFLOP/s** | V100 long-prefix Attention baseline |
| D256 Split-D / N32 | [v1.3.0](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.3.0) | **46.63–47.1 TFLOP/s** | ≈2.6× over the previous production path |
| GQA-packed wide QK/PV | [PR #286](https://github.com/1CatAI/1Cat-vLLM/pull/286) · historical measurement | **≈60.8 TFLOP/s** | 6 GQA heads packed into wider Tensor-Core GEMMs |
| FP32 QK/PV · wider local head layouts | [PR #666](https://github.com/1CatAI/1Cat-vLLM/pull/666) · Q8192/KV262144 | **69.982–71.111 TFLOP/s** | Single-V100 operator replay for TP1/TP2/TP4 local layouts, including head-group copies |
| Earlier experimental ceiling | [PR #315](https://github.com/1CatAI/1Cat-vLLM/pull/315) | **≈79 TFLOP/s** | Historical candidate; **not a Release/default quality claim** |

From **17.92 → ≈60.8 TFLOP/s**, representative long-context V100 Attention useful compute improved by roughly **3.4×** on the same generation of hardware.

These figures count useful causal QK/PV work, not whole-model TOPS.

The later FP32 QK/PV record is **71.111 / 70.221 / 69.982 TFLOP/s** for TP4 / TP2 / TP1 local head layouts. These are operator measurements on one V100-SXM2-32GB, not multi-GPU model throughput. Earlier 75–77T records predate the complete QK FP32 repair; they are not the current precision baseline. Power and clock policy also matter: the same-source 185W audit recorded 53.816T. See [shape coverage](docs/design/sm70_tp_shape_coverage.md) and [quality limits](docs/design/sm70_tp_quality_audit.md).

---

<a id="real-model-benchmarks"></a>

# 🚀 Real Model Benchmarks

## v1.5.3 · Six Real Prompt Sets

**Measured single-request tok/s / draft acceptance**, temperature 0, 20 prompts per set with natural stopping. The report also publishes C4 and temperature-0.6 throughput. C4 dataset timing includes requests ending at different times. The table reports generation speed on these prompts and accuracy is reported in the quality section below.

| Prompt set | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | --- | --- | --- |
| HumanEval | 545 / 84% | 370 / 90% | 276 / 91% |
| MBPP | 486 / 80% | 340 / 85% | 261 / 84% |
| MATH500 | 473 / 76% | 336 / 82% | 255 / 82% |
| GSM8K | 464 / 78% | 335 / 84% | 251 / 81% |
| MT-Bench | 336 / 42% | 289 / 59% | 226 / 60% |
| Chinese prose | 189 / 22% | 224 / 46% | 168 / 44% |

Measured throughput depends on prompt mix. In the same release, DFlash2 led on the HumanEval subset while native MTP4 led on the Chinese prose subset. [Release notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Detailed benchmark report](http://156.226.174.161:48152/1.5.3/#data)

## Historical Model Measurements

The table below preserves **complete-model / API / pure-decode / speculative-decode** measurements from their original PRs. They are historical evidence under separate contracts; the v1.5.3 wheel measurements are above.

| Model | Hardware / Runtime | Workload | Measured result | Evidence / Status |
|---|---|---|---:|---|
| **Qwen3.6-27B-AWQ + MTP4** | 4× V100 · TP4 · E5M2 KV · Flash-V100 · CUDA Graph | 64K decode | **100.564 tok/s** | [v1.2.2 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.2.2) · AL 4.981 / 99.52% |
| **Qwen3.6-27B-AWQ + MTP4** | same | 128K decode | **85.258 tok/s** | [v1.2.2 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.2.2) · +87.64% vs no-MTP |
| **Qwen3.6-27B-AWQ + MTP4** | same · max 256K | 261,888 context decode | **49.772 tok/s** | [v1.2.2 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.2.2) · AL 5.000 / 100% |
| **Qwen3.6-35B-A3B NVFP4** | 4× V100 · TP4 · mixed FP8 + W4A16_NVFP4 | 4096 / 1024 · no-MTP | **116.99 tok/s** | [#270](https://github.com/1CatAI/1Cat-vLLM/pull/270) |
| **Qwen3.6-35B-A3B NVFP4 + MTP4** | same | matched MTP4 run | **174.76 tok/s** | [#270](https://github.com/1CatAI/1Cat-vLLM/pull/270) · 1.49× no-MTP |
| **Qwen3.8-27B-NVFP4** | 4× V100 · TP4 · E4M3 KV · full CUDA Graph · no-MTP | exact 128K decode | **61.834 tok/s** | [#285](https://github.com/1CatAI/1Cat-vLLM/pull/285) · measured |
| **Qwen3.8-27B-NVFP4** | same | exact 256K decode | **50.376 tok/s** | [#285](https://github.com/1CatAI/1Cat-vLLM/pull/285) · measured, not projected |
| **Qwen3.8-27B-FP8** | 4× V100 · TP4 · E5M2 KV · no-MTP | 128K decode | **50.68 tok/s** | [#212](https://github.com/1CatAI/1Cat-vLLM/pull/212) release-path sweep |
| **Qwen3.8-27B-FP8** | same | 256K decode | **41.11 tok/s** | [#212](https://github.com/1CatAI/1Cat-vLLM/pull/212) release-path sweep |
| **Qwen3.8 Flash-Next-NVFP4** | 4× V100 · TP4 · V2 · full CUDA Graph · no-MTP | 8K / 512 pure decode | **80.732 tok/s** | [#415](https://github.com/1CatAI/1Cat-vLLM/pull/415) · quality-audited |
| **Qwen3.8 Flash-Next-NVFP4 + MTP4** | 4× V100 · TP4 · V2 | final cold-JIT gate | **138.26 tok/s** | [#389](https://github.com/1CatAI/1Cat-vLLM/pull/389) · AL 4.943 / 98.57% |
| **Qwen3.8-27B-NVFP4 + DFlash2** | 4× V100 · TP4 · production API | historical web prompt · 512 output | **206.06 tok/s streaming decode** | [#422](https://github.com/1CatAI/1Cat-vLLM/pull/422) · 17.463 ms/round · 3.599 emitted/round |
| **Qwen3.8-27B-NVFP4 + DFlash2** | 4× V100 · TP4 · practical API | MBPP item 28 · natural EOS | **251.60 tok/s** | [#288](https://github.com/1CatAI/1Cat-vLLM/pull/288) · AL 4.686 · EvalPlus 1/1 |
| **Qwen3.8 DFlash2 + adaptive lookup q16** | 4× V100 · TP4 · opt-in lookup augmentation | repeated-context sample | **316.27 tok/s** | [#366](https://github.com/1CatAI/1Cat-vLLM/pull/366) · 3.162 ms TPOT · special opt-in contract |
| **DeepSeek-V4-Flash** | **8× V100** · TP8 · FP8 dense + MXFP4 experts · CUDA Graph · no-spec | 1024 / 256 | **15.357 ms TPOT ≈ 65.1 tok/s** | [#181](https://github.com/1CatAI/1Cat-vLLM/pull/181) · accepted no-MTP baseline |
| **DeepSeek-V4-Flash** | **8× V100** · PP2×TP4 · no-DSpark | combined quality-checked endpoint | **73.613–73.646 tok/s** | [#344](https://github.com/1CatAI/1Cat-vLLM/pull/344) |
| **DeepSeek-V4-Flash** | same PP2×TP4 strict control | dataset-quality pair | **73.539 tok/s** | [#344](https://github.com/1CatAI/1Cat-vLLM/pull/344) · GSM8K 64/64 · HumanEval 29/32 |
| **DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XXS + DSpark5** | **8× V100** · PP2×TP4 · MRV2 · FULL graphs | 32K prompt / 1024 · code · JSON · legal · prose | **200.5 · 206.6 · 116.5 · 90.1 tok/s decode** · 1,900 tok/s prefill (2,200 at 128K) | [#1370](https://github.com/1CatAI/1Cat-vLLM/pull/1370) (open) · community result · [raw data](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4/blob/main/docs/measurements.md) |
| **DeepSeek-V4.1-Flash-1017 NVFP4 hot experts + IQ2-class rest + DSpark5** | **8× V100** · PP2×TP4 · FULL graphs · NVFP4 experts on 80-86 % of decode routes (in-sample) | 32K prompt / 1024 · code · JSON · legal · prose | **153.4 · 147.9 · 81.9 · 74.1 tok/s decode** · 997-1,065 tok/s prefill (1,220-1,274 at 128K) | community result · out-of-tree tier-map loader · [raw data](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4/blob/main/docs/measurements.md#speed-bench-rerun-2026-11-11-kernel-build) |
| **GLM-5.3-Flash-NVFP4** | 8× V100 · TP4/PP2 · E4M3 KV · no-MTP | 1K / 256 decode | **53.016 tok/s** | [#402](https://github.com/1CatAI/1Cat-vLLM/pull/402) · merged historical quality audit |

---

<a id="quality-benchmarks"></a>

# 🧪 Dataset / Quality × Throughput Benchmarks

Raw `tok/s` alone can turn optimization into a benchmark game. 1Cat-LLM therefore records **real model throughput, dataset score, natural-stop health, output validity, and speculative acceptance** together.

## v1.5.3 · Greedy Quality and Output Health

The maintainers evaluated the same questions with greedy decoding against the original 27B BF16 model. The 40 coding cases use unit-test pass counts. Deltas and 95% confidence intervals are in percentage points versus 27B BF16, as reported. The public report provides aggregates and does not include per-item responses or the interval calculation.

| Evaluation | 27B BF16 | 27B NVFP4 | Flash-Next NVFP4 |
| --- | --- | --- | --- |
| GSM8K · 300 | 285/300 (95.0%) | 290/300 (96.7%) · +1.7 [0.0, +3.7] | 289/300 (96.3%) · +1.3 [−1.3, +4.0] |
| MMLU · 400 | 336/400 (84.0%) | 331/400 (82.8%) · −1.3 [−3.3, +0.8] | 349/400 (87.3%) · +3.3 [+0.5, +6.3] |
| MBPP + HumanEval · 20 each | 21/40 (52.5%) | 21/40 (52.5%) · 0.0 | 20/40 (50.0%) · −2.5 [−7.5, 0.0] |

- When 27B NVFP4 diverged from the 27B BF16 token choice in the reported audit, the BF16 preference margin had a median of **0.20 logprob** and the NVFP4 choice stayed in the BF16 top five. Flash-Next is a different model and the report compares it by task score.
- The evaluated outputs recorded **zero garbled outputs or repetition loops**. Tested cached and cold outputs matched character for character. The report gives one aggregate 27B NVFP4 quality column and does not give separate DFlash2 and MTP4 scores.
- Fresh Docker runs covered 45 API checks for 27B DFlash2 (including image inputs) and 38 for Flash-Next. In the separate 20-minute load tests, completion/cancellation counts were **2864/544** and **958/196**, respectively, with zero reported errors. [Release validation](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3)

The retained DFlash2 coding/PPL gates below use their recorded historical configuration, including E5M2 KV where specified. They record a separate historical quality protocol.

## Qwen3.8-27B-NVFP4 + DFlash2 — Practical 16K coding gate

Contract:

- 4× V100, TP4
- NVFP4 target
- official BF16 DFlash2 drafter
- FP8 E5M2 target KV
- FlashAttention-V100
- full CUDA Graph
- prefix cache
- Mamba align
- `temperature=1.0`
- `top_p=0.95`
- `top_k=20`
- `xhigh` reasoning
- 16K natural-EOS output cap
- three predeclared sampling seeds

| Dataset | Samples | Base score | Plus score | Natural stop | Aggregate output throughput | Mean steady decode | Acceptance pooled / request |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MBPP / EvalPlus** | 96 · 93 scored | **89/93** | **80/93** | 95/96 | **213.539 tok/s** | **236.902 tok/s** | 4.061 / 4.318 |
| **HumanEval / EvalPlus** | 96 | **94/96** | **92/96** | 91/96 | **208.978 tok/s** | **245.645 tok/s** | 3.972 / 4.476 |

Evidence: [PR #346](https://github.com/1CatAI/1Cat-vLLM/pull/346) and `docs/design/sm70_dflash2_quality_audit.md`.

The first seed matches the historical target-only / no-DFlash request-seed contract. Across MBPP + HumanEval, both routes score:

```text
Base : 62 / 63
Plus : 59 / 63
```

So the 200+ tok/s speculative path is not obtained by removing the task-quality gate.

### About length-capped failures

Some coding failures are caused by **long reasoning exhausting the 16K output budget**, rather than by an invalid final solution.

Across the retained MBPP + HumanEval campaign, **6 of 192 outputs reached the 16K cap**, and **3 of those were still extractable and correct**.

For this reason, the README separates:

- executable task score,
- natural-stop rate,
- output-cap failures,
- and throughput.

It does not treat every capped sample as proof of a model-capability regression.

## Optional precise-coding profile

Using the same DFlash2 engine and the same middle seed, only client-side sampling is changed to the model's precise-coding profile:

```text
temperature = 0.6
top_p       = 0.95
top_k       = 20
```

| Dataset | Temperature 1.0 | Temperature 0.6 |
|---|---:|---:|
| MBPP | Base 27/31 · Plus 24/31 | **Base 29/31 · Plus 27/31** |
| HumanEval | Base 31/32 · Plus 31/32 | **Base 31/32 · Plus 31/32** |

Across 80 requests:

```text
Mean steady decode:
233.187 → 244.520 tok/s

Output-token / decode-time throughput:
195.817 → 201.852 tok/s

Request-mean acceptance:
4.27345 → 4.51356
```

Natural stops move from 72/80 to 70/80, so this remains an **optional precise-coding profile**, not a forced global default.

---

## Other full-model quality gates

| Model / Route | Dataset / Quality | Real throughput under the recorded contract | Status |
|---|---|---:|---|
| **Qwen3.8 Flash-Next-NVFP4 · no-MTP** | GSM8K **15/16 raw · 15/16 strict** · 16/16 natural stop | **80.935 tok/s weighted pure decode** | [#415](https://github.com/1CatAI/1Cat-vLLM/pull/415) · merged / quality-audited |
| **Qwen3.8 Flash-Next-NVFP4 · MTP4** | HumanEval8 **8/8 semantic executions** | **150.17 tok/s weighted pure decode** | [#398](https://github.com/1CatAI/1Cat-vLLM/pull/398) · merged; bounded historical gate |
| **Qwen3.6-35B-A3B NVFP4 + MTP4** | GSM8K **122/128 (95.3125%)** · 0 invalid · 0 repetitive | matched MTP run **174.76 tok/s** | [#270](https://github.com/1CatAI/1Cat-vLLM/pull/270) · merged |
| **Qwen3.6-35B-A3B NVFP4 + MTP4** | ShareGPT16 final-SHA workload | **120.096 tok/s pure decode** · **97.678 E2E output tok/s** · 241.973 prefill tok/s | [#270](https://github.com/1CatAI/1Cat-vLLM/pull/270) · merged |
| **DeepSeek-V4-Flash · PP2×TP4** | GSM8K **64/64** · HumanEval **29/32** · LongBench **44.740** | **73.539 tok/s median** | [#344](https://github.com/1CatAI/1Cat-vLLM/pull/344) · strict quality control |
| **DeepSeek-V4-Flash · PP2×TP4** | Combined route endpoint: GSM8K **62/64** · 0 invalid · coherent output | **73.613–73.646 tok/s** | [#344](https://github.com/1CatAI/1Cat-vLLM/pull/344) |
| **DeepSeek-V4.1-Flash-1017 · PP2×TP4 · IQ2_XXS** | MMLU-Pro **79.9 %** (700) · HumanEval+ **147/164** plus · LegalBench **0.716** (22 tasks) · top-1 vs original **89.0 %** | **182.8 tok/s code decode at 128K** | [#1370](https://github.com/1CatAI/1Cat-vLLM/pull/1370) (open) · community result |
| **DeepSeek-V4.1-Flash-1017 · PP2×TP4 · NVFP4 hot experts + IQ2-class rest** | against NVIDIA's NVFP4 pack: same next token **95.1 %** (IQ2_XXS row 92.2 %) · KL **0.079** nats (0.196) · changed MMLU answers **1.6 %** (15.4 %) · MMLU **83.6 %** (reference 83.8 %, 513 questions) | **115.4 tok/s code decode at 128K** | community result · first release · [raw data](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4/tree/main/quality/closeness-test) |
| **GLM-5.3-Flash-NVFP4 · no-MTP** | Max reasoning: **6/8** tasks finish within 4096 output tokens; targeted low-reasoning code rerun **2/2** AST + execution | **53.016 tok/s decode** · **266.040 tok/s 1K prefill** | [#402](https://github.com/1CatAI/1Cat-vLLM/pull/402) · merged; historical quality matrix |

---

## Tool Calling / Structured Output

Modern inference serving must do more than generate prose. DFlash2 + adaptive lookup was also tested against tool and structured-output workloads.

| Gate | Result |
|---|---:|
| **BFCL** | **29/32** |
| **ToolACE** | **12/12** |
| **NexusRaven** | **13/16** |
| **Strict JSON Schema** | **7/8** |
| Structured B1 | **12/12** |
| Structured B4 | **12/12** |
| Long prefix-state isolation | **5/5** |

These quality results match the target-only / q7 reference in the retained audit.

Runtime examples from the same development line:

```text
Ordinary q7 → adaptive q8:
168.52 → 170.98 tok/s

Repeated-context q16:
316.27 tok/s
3.162 ms TPOT
```

The q16 number is a **special repeated-context lookup-hit contract**. It is not presented as the expected throughput of every tool-calling request.

Evidence: [PR #366](https://github.com/1CatAI/1Cat-vLLM/pull/366).

---

## Distribution / PPL gate

DFlash2 is also checked at the target-distribution level.

Eight fixed WikiText 2,048-token segments, **16,376 scored prompt tokens**:

```text
Target-only PPL : 5.4993116
DFlash2 PPL     : 5.4993622
Absolute delta  : +0.0000506
Relative delta  : +0.00092%
Max segment Δ   : 0.0062143
```

The purpose of this gate is to detect cases where benchmark answers still look acceptable while speculative verification has systematically shifted the target distribution.

---

# ⚡ Why DFlash2 Can Reach 200+ tok/s

The repository contains multiple **real full-model DFlash2** throughput records:

- production web prompt: **206.06 tok/s streaming decode**, 512 output tokens, 17.463 ms/engine round;
- high-acceptance MBPP request: **251.60 tok/s**, acceptance length **4.686**, 328-token natural EOS, EvalPlus Base/Plus **1/1**;
- adaptive lookup q16 repeated-context workload: **316.27 tok/s**, explicitly a special opt-in repeated-context contract;
- the v1.5.3 release measures **545 tok/s** on 20 HumanEval prompts at temperature 0 with natural stopping. [v1.5.3 benchmark report](http://156.226.174.161:48152/1.5.3/#data)

DFlash2 throughput depends on draft acceptance, prompt repetition, verification width, context length and task type.

---

# 📏 Long Context Means More Than “It Fits in 256K”

## v1.5.3 · Single-request Long Decode and Prefix Reuse

**Measured step time (ms) / normalized decode tok/s** at temperature 0. The throughput column uses the same 70% acceptance assumption as above.

| Input | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | --- | --- | --- |
| 1K | 13.54 / 436 | 12.62 / 301 | 16.47 / 231 |
| 8K | 13.87 / 426 | 12.99 / 293 | 16.93 / 224 |
| 32K | 14.77 / 399 | 13.76 / 276 | 17.05 / 223 |
| 64K | 16.08 / 367 | 14.72 / 258 | 17.76 / 214 |
| 128K | 18.51 / 319 | 16.29 / 233 | 19.08 / 199 |
| 250K | 23.23 / 254 | 19.59 / 194 | 19.71 / 193 |

**Measured TTFT in seconds** for cold input / full prefix hit / 200-token follow-up. The follow-up appends 200 input tokens to an existing conversation and reuses cached input and generated history.

| Input | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | --- | --- | --- |
| 1K | 0.57 / 0.29 / 0.34 | 0.56 / 0.28 / 0.33 | 0.52 / 0.29 / 0.31 |
| 8K | 1.81 / 0.49 / 0.54 | 1.81 / 0.48 / 0.56 | 1.50 / 0.40 / 0.53 |
| 32K | 7.85 / 0.51 / 0.57 | 7.95 / 0.48 / 0.56 | 5.99 / 0.45 / 0.48 |
| 64K | 17.37 / 0.43 / 0.61 | 17.64 / 0.40 / 0.61 | 12.49 / 0.52 / 0.51 |
| 128K | 41.50 / 1.05 / 1.14 | 42.51 / 1.02 / 1.14 | 26.54 / 0.86 / 0.91 |
| 250K | 106.68 / 1.58 / 1.75 | 110.56 / 1.60 / 1.74 | 61.40 / 2.79 / 4.58 |

The 262144-token service limit is shared by prompt and generation. KV capacity determines how many long requests can be resident at the same time. [Release notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Detailed benchmark report](http://156.226.174.161:48152/1.5.3/#data)

## Historical Long-context Results

For Qwen3.8-27B-NVFP4, [PR #285](https://github.com/1CatAI/1Cat-vLLM/pull/285) reports real TP4 full-model long-context decode:

```text
128K : 40.561 → 61.834 tok/s
256K : 27.456 → 50.376 tok/s
```

**50.376 tok/s at 256K is the measured endpoint result.**

The PR also contains a decomposition-based projection of 52.216 tok/s, but this README intentionally uses the measured 50.376 tok/s result.

DeepSeek-V4 should also be judged by later full-model results rather than an early bring-up checkpoint:

```text
TP8 no-spec:
15.357 ms TPOT ≈ 65.1 tok/s

PP2×TP4 quality-checked endpoint:
73.613–73.646 tok/s
```

---

# 🔬 Selected Merged PR Benchmarks

| Area | PR / Contract | Control | 1Cat result | Gain |
|---|---|---:|---:|---:|
| DFlash2 q8 long verification | [#1505](https://github.com/1CatAI/1Cat-vLLM/pull/1505) · 64K / C4 · stock-clock pre-release A/B | 37.14 ms/step | **32.64 ms/step** | **12.1% lower** |
| Native MTP4 · 27B QUASAR NVFP4 | [#1491](https://github.com/1CatAI/1Cat-vLLM/pull/1491) · source A/B · V100 TP4 · E4M3 KV · 65,536 input / 256 output · C1, cold prefix, median of 3 | 18.82 ms/step | **14.34 ms/step** | **23.8% lower** |
| D256 long-prefill Attention | [#198](https://github.com/1CatAI/1Cat-vLLM/pull/198) · Q4096/KV64K · Hq6/Hkv1/D256 | 87.6001 ms | **50.4504 ms** | **1.74×** |
| D256 long-prefill Attention | #198 · Q4096/KV8K | 11.1255 ms | **5.0542 ms** | **2.20×** |
| 128-bit E5M2 XQA load | [#268](https://github.com/1CatAI/1Cat-vLLM/pull/268) · B16/17.8K operator | 0.743424 ms | **0.602112 ms** | **1.235×** |
| 128-bit E5M2 XQA load | #268 · ragged B16/32K operator | 1.171296 ms | **0.925808 ms** | **1.265×** |
| Batched long decode | #268 · B16/16K full-model pure decode | 529.071 tok/s | **570.982 tok/s** | **+7.92%** |
| Long-context decode routing | [#206](https://github.com/1CatAI/1Cat-vLLM/pull/206) · 128K TP4 | 40.8208 tok/s | **48.5431 tok/s** | **+18.92%** |
| Long-context decode routing | #206 · 180K TP4 | 36.1387 tok/s | **42.5501 tok/s** | **+17.74%** |
| E4M3 XQA long decode | [#285](https://github.com/1CatAI/1Cat-vLLM/pull/285) · exact 128K | 40.561 tok/s | **61.834 tok/s** | **+52.45%** |
| E4M3 XQA long decode | #285 · exact 256K | 27.456 tok/s | **50.376 tok/s** | **+83.48%** |
| Grouped QSA Page4 | [#387](https://github.com/1CatAI/1Cat-vLLM/pull/387) · per-layer/rank | 55.151 ms | **9.632 ms** | **5.518×** |
| QSA full-model prefill | #387 · 64K | 4,446.64 tok/s | **5,777.43 tok/s** | **+29.93%** |
| Indexed NVFP4 MoE prefill | [#390](https://github.com/1CatAI/1Cat-vLLM/pull/390) · 64K | 5,777.43 tok/s | **6,241.48 tok/s** | **+8.03%** |
| Exact target-only decode | [#415](https://github.com/1CatAI/1Cat-vLLM/pull/415) · 8K/512 · no-MTP | 65.864 tok/s | **80.732 tok/s** | **+22.57%** |
| DFlash2 NVFP4 prefill | [#417](https://github.com/1CatAI/1Cat-vLLM/pull/417) · 32K/64K | retained pre-closure | **4069.25 / 3566.94 prefill tok/s** | **+30.1% / +37.7%** |
| DeepSeek-V4 sparse MLA | [#163](https://github.com/1CatAI/1Cat-vLLM/pull/163) · sparse MLA GPU service | 46.920 ms/token | **4.392 ms/token** | **-90.64%** |
| DeepSeek-V4 TP8 no-spec decode | [#181](https://github.com/1CatAI/1Cat-vLLM/pull/181) · 8×V100 · 1024/256 | 19.342 ms TPOT false-4K graph | **15.357 ms TPOT ≈65.1 tok/s** | **~20.6% lower TPOT** |
| DeepSeek-V4 PP2×TP4 full model | [#344](https://github.com/1CatAI/1Cat-vLLM/pull/344) · 8×V100 · no-DSpark | — | **73.613–73.646 tok/s** | quality-checked endpoint |
| DFlash2 concurrent long decode | [#697](https://github.com/1CatAI/1Cat-vLLM/pull/697) · 32K/256 · C4 / C8 | 326.832 / 492.025 tok/s | **429.134 / 624.863 tok/s** | **+31.30% / +27.00%** |
| Flash-Next prefix-cache prefill | [#754](https://github.com/1CatAI/1Cat-vLLM/pull/754) · 32K · zero prefix hits | 3,046 tok/s | **5,068 tok/s** | **+66.38%** |
| Flash-Next NVFP4 MTP4 defaults | [#796](https://github.com/1CatAI/1Cat-vLLM/pull/796) · 31,744/256 · C1 | 79.832 tok/s | **92.199 tok/s** | **+15.49%** |
| Original-byte IQ3_XXS/IQ3_S pair | [#966](https://github.com/1CatAI/1Cat-vLLM/pull/966) · M8/N4352/K5120 · operator only | 86.016 μs | **57.344 μs** | **1.50×** |

The added rows retain their own baselines. #697 uses 4× V100-SXM2-32GB / TP4, NVFP4 + DFlash2 q7, E4M3 target KV and FP16 draft KV, with three warm simultaneous-request decode windows; acceptance also changes. #754 uses Flash-Next NVFP4 / MTP4, FP16 KV, prefix caching enabled and matched no-hit requests. #796 uses the same FP16-KV MTP4 recipe in both arms, with **21/21 exact paired quality outputs**; its C4 change is only +1.05%, and additional packed weights cost about 1.25 GiB/rank. #966 is a fixed-clock single-GPU cold-L2 operator comparison, not a whole-model speedup. These gains cannot be added together or substituted for the release-wheel comparison.

---

# 🧠 128-bit Loads: Not a Cosmetic Vectorization Change

[PR #268](https://github.com/1CatAI/1Cat-vLLM/pull/268) does more than replace a narrow type with a wider C++ type.

Inside real paged-KV partitions, it:

- reuses the Page ID;
- merges two `half8` conversion groups;
- issues one aligned 128-bit cache load;
- keeps softmax, PV, partition boundaries, and reduction order unchanged.

NCU evidence:

```text
L1 global-load requests:
656,443 → 383,814
-41.53%

Executed warp instructions:
97,998,831 → 83,583,696
-14.71%

Long-scoreboard stall:
39.14% → 30.10%

Eligible warps / scheduler:
0.55 → 0.65

B16 / 17.8K kernel duration:
648.352 → 499.520 μs
-22.95%
```

DRAM bytes stay nearly unchanged.

The gain comes from **fewer fragmented loads, lower address/dependency pressure, and a more continuous operand feed**, not from magically reducing the model size.

---

# ✅ Correctness / Quality Gates

1Cat-LLM does not treat a good-looking TPS number as sufficient evidence.

Representative gates include:

- [#198](https://github.com/1CatAI/1Cat-vLLM/pull/198): 64K full-model A/B/A 64-token IDs, text, and SHA256 match; random paged-KV, gathered-dense, and Split-KV3 have separate numerical gates.
- [#268](https://github.com/1CatAI/1Cat-vLLM/pull/268): uniform/ragged B4/B8/B12/B16, page256/page800, 12K–32K operator A/B is **bitwise exact**.
- [#285](https://github.com/1CatAI/1Cat-vLLM/pull/285): 128K and 256K E4M3 XQA endpoints both emit the complete 64 tokens and preserve their matching control streams.
- [#346](https://github.com/1CatAI/1Cat-vLLM/pull/346): structured API **24/24**, long alternating-prefix state **5/5**, multi-seed MBPP/HumanEval quality gates, and target-only/DFlash2 WikiText PPL **5.4993116 / 5.4993622**.
- [#387](https://github.com/1CatAI/1Cat-vLLM/pull/387): grouped QSA replay is deterministic; arithmetic, Chinese-language, and performance-case token hashes match the retained baseline.
- [#415](https://github.com/1CatAI/1Cat-vLLM/pull/415): GSM8K **15/16 strict**, natural stop **16/16**, zero capped outputs, zero structurally invalid outputs.
- [#427](https://github.com/1CatAI/1Cat-vLLM/pull/427): 1.5.0 RC isolated install passes `/v1/models`, `/metrics`, normal chat, streaming/non-streaming tool calls, JSON Schema, and repeated-prefix checks; a 10,017-token prefix moves from **2.642 s cold → 0.164 s cached**.

---

<a id="flashattention-v100"></a>

# 🔥 FlashAttention-V100

## We are not just “making FlashAttention compile on V100.”

## We are rebuilding the dataflow for Volta

FlashAttention is fundamentally an **IO and scheduling problem**:

- reduce HBM round trips;
- keep Q/K/V and intermediate state on-chip as long as possible;
- increase reuse;
- reduce materialization;
- reduce barriers;
- continuously feed Tensor Cores.

Modern FlashAttention implementations are designed around Ampere, Hopper, and newer GPUs.

Tesla V100 is SM70.

It does not have:

- Ampere `cp.async`;
- Turing/Ampere-style `ldmatrix` data paths available to newer Tensor-Core kernels;
- Hopper TMA;
- native FP8 Tensor Cores;
- Blackwell FP4 Tensor Cores.

A direct compatibility port may run, but it often leaves the GPU underfed.

That is why 1Cat-LLM rebuilds the execution path around the capabilities Volta actually has.

---

# ⚙️ Software-Reconstructed Async / Matrix Feed on SM70

We do **not** claim that V100 executes `cp.async` or `ldmatrix`.

Instead, 1Cat-LLM reconstructs the **design goals behind those mechanisms** using:

```text
LDG
STS
LDS
register prefetch
double buffering
Shared Memory swizzle
explicit HMMA fragment mapping
cross-tile / cross-stage software pipelining
```

The objective is the same:

```text
overlap memory movement with compute
        ↓
increase on-chip reuse
        ↓
shorten dependency chains
        ↓
reduce barriers and replay
        ↓
keep HMMA continuously fed
```

Representative techniques include:

- register prefetch and double buffering;
- overlap next-K tile loading with current QK compute;
- pre-stage PV operands while HMMA is still executing;
- phase-swizzled Shared Memory layouts;
- 128-bit vectorized access;
- explicit QK/TN and PV/TT HMMA fragment ownership;
- software scheduling across tile and stage boundaries.

> **We do not emulate a `cp.async` instruction.**
>
> **We rebuild the memory/computation overlap that modern hardware instructions are designed to provide.**

---

# Layer 1 — Move KV Cache Correctly, Wide, and Once

Paged KV maps logical tokens onto physical pages.

A naive SM70 path repeatedly:

```text
load Page ID
calculate address
load narrow FP8 fragment
convert
repeat
```

That wastes cycles on address work, dependency waits, and scalar memory traffic.

The 128-bit XQA work in [#268](https://github.com/1CatAI/1Cat-vLLM/pull/268) reuses page metadata and performs paired aligned loads.

Representative full-model batch results include:

```text
B16 / 16K:
529.071 → 570.982 tok/s
+7.92%
```

The corresponding operator gain reaches roughly **21%–26.5%** on representative long-context XQA shapes.

---

## Layer 2 — Rewrite D=256 Attention as a Volta-Native Pipeline

After reducing data-movement overhead, the Attention body itself is restructured.

Key components include:

## D256 Split-D

Split D=256 into four D64 slices.

Paired warps share QK probability work while increasing PV parallelism without recomputing the same QK work.

## N32 Online Softmax

Retain causal online-softmax and FP32 accumulation contracts without materializing a full score matrix.

## K-stage Ping-Pong

Alternate K/D64 panels across Shared Memory stages to reduce barrier and wait pressure.

## Split-KV3

Split long-prefix KV work into three partitions where useful, then merge FP32 partial state.

## GQA Multi-Head Packing

Pack six GQA query heads into wider Tensor-Core work.

## Wide QK / PV

Turn many fragmented small Tensor-Core operations into larger, more regular QK/PV GEMM-style work.

## Prefix / Causal-Tail Separation

Schedule the fully visible long prefix separately from the exact causal tail and merge the online-softmax state.

This optimization family evolved through [PR #198](https://github.com/1CatAI/1Cat-vLLM/pull/198), later D256 / Split-KV3 work, [v1.3.0](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.3.0), and [PR #286](https://github.com/1CatAI/1Cat-vLLM/pull/286).

The result:

```text
17.92 TFLOP/s
    ↓
46.63–47.1 TFLOP/s
    ↓
≈60.8 TFLOP/s
```

Same GPU generation. Same Tensor Cores.

The software stopped wasting them.

> ≈79 TFLOP/s is retained as an experimental research ceiling, not as the default production quality claim.

Later work extends this dataflow to **Q8000/Q8192, multiple requests and TP1/TP2/TP4 local head layouts**, with FP32 QK/PV accumulation. The qualified full-FP32 operator record reaches roughly **70–71 TFLOP/s** under the recorded conditions. Subsequent fixes cover short-chunk causal visibility, missed score maxima, overflowing score tiles and tail-intermediate range: [#820](https://github.com/1CatAI/1Cat-vLLM/pull/820), [#850](https://github.com/1CatAI/1Cat-vLLM/pull/850), [#851](https://github.com/1CatAI/1Cat-vLLM/pull/851), [#875](https://github.com/1CatAI/1Cat-vLLM/pull/875). Historical peak numbers do not replace these numerical checks.

---

# Layer 3 — Sparse Attention Must Also Be Native to V100

Qwen3.8 Flash Next QSA requires more than “select fewer tokens.”

The runtime must also handle:

- sparse block selection;
- physical-page mapping;
- Page4 K/V reuse;
- exact per-row masks;
- final QK/PV computation.

[PR #387](https://github.com/1CatAI/1Cat-vLLM/pull/387) groups eight adjacent query rows so overlapping Page4 K/V blocks are loaded once while preserving an exact 4-bit mask per row.

It then uses Volta WMMA directly for QK and PV.

Representative results:

```text
Old QSA path:
55.151 ms/layer/rank

Grouped Page4:
9.632 ms/layer/rank
+0.362 ms planner

Attention speedup:
5.518×
```

Full-model pure-prefill improvements:

```text
32K  : +32.36%
64K  : +29.93%
131K : +32.69%
```

---

# 🧩 Profiling-Driven Optimization

1Cat-LLM does not stop when one kernel becomes fast.

When QSA was accelerated, profiling showed the next hotspot had moved into NVFP4 MoE prefill.

[PR #390](https://github.com/1CatAI/1Cat-vLLM/pull/390) then removed the `[tokens × topK, hidden]` input-expansion bottleneck by using indexed W13 execution.

Representative results:

```text
8K operator chain:
6.026752 → 4.235264 ms
1.423×

Full-model pure prefill:
32K  : 5998.65 → 6507.10 tok/s
64K  : 5777.43 → 6241.48 tok/s
131K : 5450.92 → 5871.47 tok/s
```

[PR #393](https://github.com/1CatAI/1Cat-vLLM/pull/393) then fused exact FP16 SwiGLU, split the N320 W13 tail into N256+N64, and removed wasted tail-tile work.

This is the optimization philosophy of the project:

> **Profile the real model, move the bottleneck, profile again.**

---

# 🎯 Target-Only Decode Before Speculative Decoding

Before relying on DFlash2 or MTP, the target model itself must be fast.

[PR #415](https://github.com/1CatAI/1Cat-vLLM/pull/415) reports Qwen3.8-Flash-Next-NVFP4 on 4× V100:

```text
8K input / 512 output
no MTP
full CUDA Graph

Control:
65.864 tok/s
15.183 ms TPOT

Candidate:
80.732 tok/s
12.387 ms TPOT
```

That is **target-only throughput**.

The route also passes:

```text
GSM8K: 15/16 strict
Natural stop: 16/16
Weighted natural-output decode: 80.935 tok/s
```

---

<a id="dflash2-sm70"></a>

# ⚡ DFlash2 on SM70

Traditional autoregressive decode requires one target-model pass per emitted token.

DFlash2 changes the execution model.

A block-diffusion draft model proposes several future tokens and the target verifies them together.

The effective service loop becomes:

```text
draft several candidates
        ↓
target verifies a block
        ↓
accept multiple tokens
        ↓
advance by more than one token per target round
```

For Qwen3.8 DFlash2, the release-oriented SM70 stack also optimizes:

- draft Attention;
- selector;
- grouped verifier;
- GDN metadata;
- sparse rejection;
- NVFP4/QPN paths;
- sampling;
- CUDA Graph;
- prefix state;
- Mamba align;
- tool / structured-output state.

The draft Attention itself uses:

```text
FLASH_ATTN_V100
```

rather than falling back to an unrelated generic path.

---

# DFlash2 Long-Context Decay

Long context must not make speculative verification cost grow unnecessarily.

[PR #328](https://github.com/1CatAI/1Cat-vLLM/pull/328) changes the non-anchored paged-prefill loop so it begins at the first sliding-window tile actually used by the draft.

At 256K:

```text
Draft attention:
0.422912 → 0.246784 ms/layer

Five-layer projection:
2.114560 → 1.233920 ms
```

Candidate medians:

```text
32K  : 0.252928 ms
128K : 0.243712 ms
256K : 0.246784 ms
```

The post-32K context slope is nearly eliminated for that draft-attention component.

---

# 🧵 Concurrency Must Survive New Prefill

Four decoders running alone are one workload. Four decoders sharing the GPU with new long prompts are another.

The newer SM70 path combines batched FP4/FP8 projections, joint draft attention, shared GDN metadata, long-context verification and sampling workspace reuse. [#697](https://github.com/1CatAI/1Cat-vLLM/pull/697), [#706](https://github.com/1CatAI/1Cat-vLLM/pull/706) and [#708](https://github.com/1CatAI/1Cat-vLLM/pull/708) retain separate operator and full-model comparisons.

[PR #860](https://github.com/1CatAI/1Cat-vLLM/pull/860) adds an adaptive mixed-prefill budget while preserving resident decode capacity and hybrid prefix replay. On its recorded **27B QUASAR NVFP4 + DFlash2 / 4× V100-SXM2-32GB / TP4 / E4M3 / 256K-capacity** deployment, two sustained decoders share the GPU with two incoming 32K prompts:

| Metric during incoming prefill | Control | Candidate |
|---|---:|---:|
| Resident output | 6.88 tok/s | **30.34 tok/s** |
| Longest output-update gap | 2.873 s | **0.310 s** |
| First / second incoming TTFT | 14.287 / 20.631 s | **17.994 / 35.491 s** |

These are medians of two warm measured runs after warmup, using the PR's two-NVLink-pair topology. Resident EOS is disabled to sustain the load; incoming requests complete naturally. **Shorter decoder stalls trade against longer incoming TTFT.** The 250 ms step target is a soft scheduler target, not a latency guarantee. This is a historical merged PR run with its own scheduler recipe. The v1.5.3 test profile sets `--mixed-prefill-step-latency-ms 0`.

Recent work also parallelizes compatible small-query draft attention ([#944](https://github.com/1CatAI/1Cat-vLLM/pull/944)) and reduces synchronization in TP4 all-reduce plus RMSNorm ([#957](https://github.com/1CatAI/1Cat-vLLM/pull/957)). Each keeps its measured precision, shape and topology limits; their small single-request gains are not advertised as a universal concurrency multiplier.

---

# 🔢 Quantization / Operator Stack

V100 predates many of the formats used by current LLM checkpoints.

1Cat-LLM therefore treats quantization support as an **operator-design problem**, not only a loader problem.

Current SM70 work includes:

- AWQ / W4A16;
- TurboMind SM70 kernels;
- compressed-tensors;
- FP8 E4M3 / E5M2 KV storage;
- ModelOpt NVFP4;
- MXFP4;
- standalone GGUF metadata, tokenizer and architecture adapters;
- original-block GGUF affine / codebook operators with capability-based fallback;
- Quark W4A16 INT4 / UINT4;
- QPN8;
- QPN4;
- QPN2;
- grouped MoE;
- exact-shape decode GEMV;
- custom SM70 sampling paths.

The goal is not:

> “The dtype parses.”

The goal is:

> **The quantized format becomes a usable high-performance serving path on Volta.**

---

<a id="gguf-support"></a>

# 🗂️ GGUF: Keep the Checkpoint, Rebuild the Execution

More model choice starts with more usable checkpoints.

GGUF brings community quantizations into the supported model paths, giving users more ways to balance model size, memory use and quality. 1Cat-LLM connects that choice to native kernels and the serving stack, with coverage and measurements recorded below.

Current main can read standalone GGUF metadata, Qwen BPE tokenizers and embedded chat templates. Native adapters cover Qwen3.5 dense, Qwen3.5 MoE, Qwen4Exp / Flash-Next and DFlash2 drafts, with tensor-parallel storage and mixed tensor types handled explicitly: [#809](https://github.com/1CatAI/1Cat-vLLM/pull/809), [#876](https://github.com/1CatAI/1Cat-vLLM/pull/876), [#888](https://github.com/1CatAI/1Cat-vLLM/pull/888), [#895](https://github.com/1CatAI/1Cat-vLLM/pull/895).

The operator work keeps original quantization information through layout preparation, selects measured TurboMind SM70 routes and retains packaged native/reference fallbacks. Compatible IQ3_S, IQ4_XS and IQ3_XXS gate/up pairs can share activations without replacing the checkpoint with a newly quantized model.

[PR #966](https://github.com/1CatAI/1Cat-vLLM/pull/966) admits seven additional IQ3_XXS/IQ3_S mixed pairs at M8/N4352/K5120, with FP32 dot products and split-K reduction. The combined mixed-pair coverage is **18/40 layers and 48.463% of mixed-pair source bytes** in that measured model. Other shapes retain canonical dispatch. The Q4_K records in [#968](https://github.com/1CatAI/1Cat-vLLM/pull/968) prepare lossless storage only; they do not add a new accelerated model route.

One retained **Flash-Next GSQ-RCO IQ3_S + FP16 MTP4** development composition reports:

| Workload | Full round | Measured decode |
|---|---:|---:|
| C1 · 8192 input / 256 output | **26.072 ms** | **92.267 tok/s** |
| C4 · 128 input / 1024 output per request | **52.059 ms** | **280.441 aggregate tok/s** |

Evidence: [#940](https://github.com/1CatAI/1Cat-vLLM/pull/940) and [the complete workload record](docs/design/sm70_flashnext_gguf_mtp4_operator_routes.md). These use a named development build on **4× V100-SXM2-32GB / TP4**, direct NVLink ring edges, FP16 activation/KV, FP32 SSM state and FULL decode graphs. Fixed-length greedy timing ignores EOS and is repeated three times; four separate natural-EOS prompts match the original outputs. Longer timing trajectories differ across versions, and the **15–17 ms round goal remains open**.

Adapter support, kernel admission and model-quality qualification are separate milestones. The dense and DFlash2 adapters have recorded loading/generation checks; the MoE adapter PR alone does not establish broad 35B quality or throughput. Consult the [GGUF controls](docs/design/gguf_v100_control.md) and each model's recorded gates. Pair the tagged runtime with the model-specific GGUF configuration and quality evidence.

---

# Qwen3.6-35B-A3B NVFP4

[PR #270](https://github.com/1CatAI/1Cat-vLLM/pull/270) adds an exact SM70 route for mixed ModelOpt NVFP4 checkpoints.

Highlights:

- FP8 dense projections;
- W4A16_NVFP4 routed/shared experts;
- grouped TurboMind MoE;
- duplicate expert-slot preservation;
- mixed-precision GDN routing;
- MTP cold-start warmup.

Matched no-MTP:

```text
AWQ:
prefill 0.3813 s
decode 113.71 tok/s

NVFP4:
prefill 0.4216 s
decode 116.99 tok/s
```

MTP4:

```text
174.76 tok/s
1.49× NVFP4 no-MTP
```

Quality:

```text
GSM8K:
122/128
95.3125%

invalid outputs:
0

repetitive records:
0
```

---

<a id="deepseek-v4"></a>

# DeepSeek-V4 on V100

DeepSeek-V4 work extends beyond a single sparse-attention kernel.

The SM70 stack includes work around:

- sparse MLA;
- FP8 dense projections;
- MXFP4 experts;
- grouped MoE;
- Indexer;
- KPool;
- Q normalization / RoPE / KV insertion;
- custom TP4 all-reduce;
- PP2×TP4 execution;
- exact GEMV hot paths.

Representative results:

```text
TP8 no-spec:
≈65.1 tok/s

PP2×TP4 strict quality control:
73.539 tok/s

PP2×TP4 combined endpoint:
73.613–73.646 tok/s
```

Strict quality control:

```text
GSM8K    : 64/64
HumanEval: 29/32
LongBench: 44.740
```

## DeepSeek-V4.1-Flash-1017 · Native PP4×TP4

[#1482](https://github.com/1CatAI/1Cat-vLLM/pull/1482) validates the original FP8 32×32 dense / MXFP4 expert checkpoint with Engram and DSpark5 on **four Dell C4140 nodes**, each with four V100-SXM2 32GB GPUs and connected by InfiniBand. The release notes record a 1053 MHz GPU memory clock for this cluster. The source-built configuration allocates a **1,048,576-token** service window. The longest reported timed request is **512K**, with 23.65 ms per decode round and about 133 s TTFT. Native PP4 re-prefills requests because it runs with prefix caching disabled.

| 1K prompt, temperature 0 | C1 | C2 | C4 | C8 | C16 | C32 | C64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured ms per decode round | 19.3 | 19.7 | 24.8 | 35.1 | 49.5 | 77.5 | 135.7 |
| Release report estimate, aggregate tok/s | 202 | 396 | 628 | 888 | 1264 | 1600 | 1856 |

The estimate uses approximately 3.9 emitted tokens per DSpark round, with observed acceptance varying by case. The PR independently reports **1809 aggregate tok/s** at C64 / 1K and **249 tok/s** for a single HumanEval request. The PR also reports **297/300 GSM8K**, **349/400 MMLU**, **9/9 needle retrieval** across 16K/128K/512K, and **722 requests / zero errors** in its 20-minute soak. Concurrent and single-request outputs can differ at the token level on this configuration. These results come from the source-build PR validation. [PR measurements](https://github.com/1CatAI/1Cat-vLLM/pull/1482) · [Release launch report](http://156.226.174.161:48152/1.5.3/#launch)

Build the native extension and prepare the checkpoint, Engram data and DSpark draft on each node. The V1-era C4140 handoff notes left the tree with the V1 archive; on V2, generate the Engram sidecars from the checkpoint with `onecat engram --model <checkpoint> --out <dir>` and follow [docs/sm70_deployment_guide.md](docs/sm70_deployment_guide.md) §3 for the full PP4×TP4 procedure. Copy the long-context YAML from the release report. Before launch, set the actual model paths, master address, node IPs, NCCL interfaces and CPU affinity for your cluster. The tagged `run_pp4.sh` launcher referenced C4140-specific paths and addresses from the V1 tree. Run the following on each node after adapting its launcher, starting ranks 3, 2, 1 and then 0 (the API node).

```bash
export V41_CONFIG="$HOME/v41/serve-native-pp4-long.yaml"
export VLLM_V41_BATCH=1 VLLM_V41_WINDOW_RING=0 VLLM_V41_PP_MICRO=1 VLLM_V41_PP_AHEAD=1
export VLLM_V41_LAZY_OUTPUT_IDS=1 VLLM_V41_PROPOSE_GRAPH=1 VLLM_V41_INDEX_SHARD=1
export VLLM_V41_PREFILL_PIPELINE=1 VLLM_V41_HC_GEMM=1 VLLM_V41_LIVE_TABLE=1
export VLLM_V41_FAST_READD=1 VLLM_V41_TOPP_NO_FENCE=1
# Set RANK to the local node's PP rank (0 through 3).
"$HOME/v41/run_pp4.sh" "${RANK:?Set the local pipeline rank}"
```

---

# GLM-5.3 on V100

The current GLM-5.3 SM70 path uses:

- ModelOpt NVFP4 MoE;
- FP16 non-expert weights;
- FP8 E4M3 KV;
- TP4 / PP2;
- sparse MLA;
- exact KDA GEMV;
- fused KDA f/g;
- mHC;
- custom all-reduce;
- full decode CUDA Graph.

Retained stability result:

```text
Decode:
53.013085
53.018516
53.017527 tok/s

Mean:
53.016376 tok/s

Mean TPOT:
18.862097 ms
```

1K prefill:

```text
266.039984 tok/s
```

The quality audit also records a reasoning-mode caveat: Max reasoning can exhaust the output budget on concise code tasks, while the targeted low-reasoning rerun completes and passes both AST and external execution checks.

The figures above remain the historical no-MTP audit. Later merged work integrates GLM DFlash2 with the current scheduler, TP8 verifier and PP2 KV-capacity handling: [#501](https://github.com/1CatAI/1Cat-vLLM/pull/501), [#503](https://github.com/1CatAI/1Cat-vLLM/pull/503). Those changes do not turn the 53.016 tok/s no-MTP record into a DFlash2 benchmark.

---

# 🎬 Native Image / Video Workflows

The repository also contains native **MiniMax H3 audio/video generation** and **Z-Image Turbo / Base image jobs**. H3 work covers SM70 attention, tensor-parallel execution, weight residency, export and actual lifecycle/denoise progress. Z-Image adds persistent asynchronous jobs, synchronous compatibility, cancellation and restart handling: [#557](https://github.com/1CatAI/1Cat-vLLM/pull/557), [#583](https://github.com/1CatAI/1Cat-vLLM/pull/583), [#585](https://github.com/1CatAI/1Cat-vLLM/pull/585).

The recorded V100 workflow checks include 1024-square Turbo/Base images and H3 text/keyframe/reference-image video at 1344×768, 107 frames and 24 fps with stereo audio. These are bounded workflow checks, not qualification of every duration, model variant or final release-wheel configuration. See [native creative jobs](docs/design/native_media/CREATIVE_JOBS.md) for the tested recipes and limits.

---

# 🧠 What We Mean by “Make Volta Fast Again”

We do **not** claim V100 has the same theoretical peak as A100, H100, or Blackwell.

The point is different.

A large amount of modern inference software simply does not seriously optimize for SM70 anymore.

That creates two gaps:

```text
hardware-generation gap
+
software-neglect gap
```

1Cat-LLM works on the second gap.

When representative Attention useful compute moves from:

```text
17.92 TFLOP/s
```

to:

```text
46–47 TFLOP/s
```

and then to:

```text
≈60.8 TFLOP/s
```

while real 27B 256K decode still reaches:

```text
50.376 tok/s
```

the conclusion is not that V100 “became A100.”

The conclusion is:

> **Software stopped wasting V100.**

---

<a id="installation"></a>

# 📦 Installation

The [v1.6.0 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0) ships a **Linux x86_64, CPython 3.12, CUDA 12.8** wheel (176 MB, with all 21 SM70 native extensions and 110 `sm_70` cubins) and a Docker build bundle (171 MB). Use an NVIDIA driver compatible with CUDA 12.8. The wheel pins PyTorch 2.10.0+cu128 and bundles the SM70 extensions. Use a CUDA 12.8 Toolkit with `nvcc` on `PATH` and a C++ compiler for JIT compilation. The FlashQLA GDN prefill route can use its bundled precompiled kernel when TileLang cannot find `nvcc`. The Docker build uses Ubuntu 24.04 and includes both compilers. [GDN fallback #1400](https://github.com/1CatAI/1Cat-vLLM/pull/1400)

The wheel's bundled native libraries reference **GLIBC 2.38** and **GLIBCXX 3.4.30**. Use a host that provides those versions or build the Ubuntu 24.04 release image.

## Hardware and Checkpoints

| Profile or path | Hardware evidence | Checkpoint and scope |
| --- | --- | --- |
| Qwen4-35B-A3B-NVFP4 + MTP4 | 4× V100-SXM2 32GB, NVLink, TP4 · TP1 / TP2 also verified | Qwen4-35B-A3B-NVFP4 with built-in MTP, 1M context, RAM-PLE · [v1.6.0 release-wheel measurements](http://156.226.174.161:48152/1.6.0/) |
| Qwen4-35B-A3B-NVFP4 + DFlash2-7 | 4× V100-SXM2 16GB or 32GB, TP4 | Qwen4-35B-A3B-DFlash2 draft, block = 8, 256K context · [v1.6.0 measurements](http://156.226.174.161:48152/1.6.0/#concurrency) |
| 27B DFlash2 q7 | 4× V100-SXM2 32GB, NVLink, TP4 | [Unsloth Qwen3.8-27B NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) and [pinned DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/tree/dedf8df68adfb1afeaf7b7480c0a0243108177b4) · release-wheel measurements |
| Native 27B MTP4 | Same 4×32GB release setup | Unsloth 27B NVFP4 with built-in MTP · same-wheel measurements. QUASAR NVFP4 and FP8 at TP2/TP4 have separate [PR tests](https://github.com/1CatAI/1Cat-vLLM/pull/1491) |
| Flash-Next MTP4 | 4× V100-SXM2 32GB, NVLink, TP4 | [RadixArk Flash-Next NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) is a project-listed checkpoint. The release recipe uses an MTP checkpoint directory and host-backed QSA KV |
| DeepSeek-V4.1-Flash-1017 | 4× Dell C4140, 16× V100-SXM2 32GB in total, PP4×TP4 | [Original checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), native FP8/MXFP4, DSpark5 · source-build test in [#1482](https://github.com/1CatAI/1Cat-vLLM/pull/1482) |
| Other model paths | Model- and topology-specific evidence | See the Qwen3.6 AWQ/NVFP4, Qwen3.8 FP8, GGUF, DeepSeek-V4 and GLM-5.3 sections. Turing SM75 has individual merged paths such as [GDN prefill](https://github.com/1CatAI/1Cat-vLLM/pull/1228) and an [FA2 build change](https://github.com/1CatAI/1Cat-vLLM/pull/1346). The published release matrix covers SM70 |

The release recommends **at least 64 GB host RAM**; Qwen4 RAM-PLE keeps about 6 GiB of FP8 PLE resident in host memory. The table below keeps the v1.5.3 benchmark report's startup and memory observations on its TP4 test host. The TP2 results come from separate source builds.

| Measured resource | 27B DFlash2 | 27B MTP4 | Flash-Next MTP4 |
| --- | ---: | ---: | ---: |
| Per-GPU VRAM after start / peak | 27.2 / 28.6 GiB | 26.3 / 26.3 GiB | 29.9 / 30.6 GiB |
| Reported KV capacity | 1,308,270 tokens | 1,598,295 tokens | 378,652 tokens with history in host RAM |
| Host launch with a warm compile cache | 125 s | 114 s | 342 s |
| Docker empty-cache launch / restart | 323 / 122 s | — | 624 / 343 s |

[Release resource and startup measurements](http://156.226.174.161:48152/1.5.3/#data)

## Wheel

With `uv` and `curl` installed, download the wheel and checksum file from the same release.

```bash
release_base=https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.0
wheel=1cat_vllm-1.6.0+cu128-cp312-cp312-linux_x86_64.whl
curl -fL -o "$wheel" "$release_base/1cat_vllm-1.6.0%2Bcu128-cp312-cp312-linux_x86_64.whl" &&
  echo "6af70acb14a57367aa555f87ae22efcc6f6732420f50eed4b7690c1a954363be  $wheel" | sha256sum -c - &&
  uv venv --python 3.12 .venv &&
  uv pip install --python .venv/bin/python "./$wheel" &&
  source .venv/bin/activate
```

Check the installed build and visible GPU before starting a model.

```bash
python - <<'PY'
from importlib.metadata import version

import flash_attn_v100
import torch

print(version("1cat-vllm"), torch.__version__, torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
```

| Artifact | Size | SHA256 |
| --- | ---: | --- |
| [`1cat_vllm-1.6.0+cu128-cp312-cp312-linux_x86_64.whl`](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.0/1cat_vllm-1.6.0+cu128-cp312-cp312-linux_x86_64.whl) | 176 MB | `6af70acb14a57367aa555f87ae22efcc6f6732420f50eed4b7690c1a954363be` |
| [`1cat-vllm-1.6.0-docker.tar.gz`](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.0/1cat-vllm-1.6.0-docker.tar.gz) | 171 MB | `7273ae0b5993aa6515cfad8a984e06c6a670c26ac9de973d0eac2c90b3152617` |

[v1.6.0 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0) · [Release artifacts and integrity](http://156.226.174.161:48152/1.6.0/#artifacts)

## Docker and 1Cat Studio

Docker requires a CUDA-compatible host driver and the NVIDIA Container Toolkit. The build contacts Ubuntu, PyPI, PyTorch and NVIDIA package sources. Mount model directories under `/models` using the names in the launch commands below. `MODEL=qwen4-35b` and `MODEL=qwen4-35b-dflash2` use the Qwen4 directory names from the [Qwen4 launch recipes](#launch-recipes); the bundle also provides `27b-mtp` and `inkling2` presets. `MODEL=27b` expects `Qwen3.8-27B-NVFP4` and `Qwen3.8-27B-DFlash2`; `MODEL=flashnext` uses the MTP layers bundled in `Qwen3.8-Flash-Next-NVFP4` automatically (an external `Qwen3.8-Flash-Next-mtp` directory is optional). The entrypoint also forwards trailing CLI arguments (`"$@"`) in addition to `EXTRA_ARGS`. The bundle's `README-docker.en.md` documents mirrors and environment options.

```bash
archive=1cat-vllm-1.6.0-docker.tar.gz
curl -fLO "https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.0/$archive" &&
  echo "7273ae0b5993aa6515cfad8a984e06c6a670c26ac9de973d0eac2c90b3152617  $archive" | sha256sum -c - &&
  tar -xzf "$archive" &&
  docker build -t 1cat/vllm-v100:1.6.0 1cat-vllm-1.6.0-docker
```

```bash
docker run -d --name vllm-qwen4-35b --runtime=nvidia --gpus all --network host --ipc=host \
  --ulimit memlock=-1 -e MODEL=qwen4-35b -e MAX_NUM_SEQS=8 -e PORT=8000 \
  -v /data/models:/models:ro -v vllm-cache-160:/cache \
  1cat/vllm-v100:1.6.0
```

Select `MODEL=27b` or `MODEL=flashnext` for the Qwen3.8 presets. The released Docker entrypoint exposes `VLLM_API_KEY`, `MAX_NUM_SEQS` and `MAX_MODEL_LEN` as environment options. In 1Cat Studio, install the **1.6.0** runtime and select it in the model configuration. For rollback, select the prior Studio runtime, reinstall its verified wheel in a separate environment, or restart with the prior Docker image and its matching cache volume. [Release deployment and rollback](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.0)

---

<a id="launch-recipes"></a>

# ▶ Qwen4-35B-A3B-NVFP4 + Native MTP4

v1.6.0 writes the Qwen4-35B-A3B-NVFP4 production profile into the SM70 auto-configuration engine, so the zero-config command in [Quick Start](#quick-start) applies all 17 optimizations. The explicit command below spells out the same production settings: native MTP4 with no draft model, a 1M-token context and eight concurrent sequences. [1.6.0 launch parameters](http://156.226.174.161:48152/1.6.0/#launch)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
vllm serve /models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --tensor-parallel-size 4 \
  --dtype half \
  --max-model-len 1048576 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --attention-backend FLASH_ATTN_V100 \
  --block-size 2048 \
  --mamba-block-size 2048 \
  --enable-prefix-caching \
  --partial-prefix-cache \
  --enable-prompt-tokens-details \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"video": 0, "audio": 0}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code
```

| Feature | v1.6.0 default (zero-config) | Notes |
| --- | --- | --- |
| Vision | `image` unlimited, `video=0`, `content_format=openai` | Multi-image segments pass through the native template intact |
| Prefix cache and telemetry | `enable_prefix_caching` · `partial_prefix_cache` · `prompt_tokens_details` | 2048-token block-boundary caching; OpenAI responses report `cached_tokens` |
| Tool calling | `enable_auto_tool_choice` + `tool_call_parser=qwen3_coder` | Works with OpenAI function calling, Claude Code and agent frameworks |
| Reasoning | `reasoning_parser=qwen3`, switched per request by `enable_thinking` | Keeps the `</think>` boundary; reasoning and content are separated with no leakage |
| Concurrency and speculation | `max_num_seqs=8` · `max_num_batched_tokens=8192` · MTP k=4 | 315 tok/s single request, 1,042 tok/s steady at C=8; switch to DFlash2-7 below |
| Context and KV | `max_model_len=1,048,576` · KV FP16 · Mamba SSM FP32 | 1,654,375 GPU KV tokens on 4×32GB (1.58× of 1M, 6.3× of 262K) |

## Qwen4-35B-A3B-NVFP4 / FP8 + DFlash2-7 (Maximum Speed)

DFlash2 with seven draft tokens (block = 8) works out of the box on both 4×16GB and 4×32GB V100s with zero manual environment variables:

- **NVFP4 (4×16GB, stock 877 MHz)**: **`5.23 ms/round`** (`786–855 tok/s`) on short contexts, **`15.6K HTTP tok/s`** cold `16K` prefill (`20K+ GPU tok/s` chunk), **`6.46 ms/round`** (`657 tok/s`) at `100K` context, and steady concurrency **C=2 `8.86 ms` (`839 tok/s`) / C=4 `12.67 ms` (`1,309 tok/s`) / C=8 `19.99 ms` (`1,601 tok/s`)**.
- **FP8 (4×32GB)**: Powered by zero-spill `FAST_K2048_FP8` and `w2_fused_1k/m64` kernels (90%+ HBM2 roofline) with near-parity to NVFP4 across all concurrencies (4×32GB @ 1107 MHz: C=1 **`5.22 ms/round`** / `800 tok/s`, C=2 **`8.79 ms`** / `893 tok/s`, C=4 **`13.01 ms`** / `1,191 tok/s`, C=8 **`20.24 ms`** / `1,516 tok/s`, 60K context **`6.22 ms/round`**).

```bash
# Zero-config launch (auto-tunes 4×16GB / 4×32GB KV budget, 1024-token blocks,
# FLASH_ATTN_V100, probabilistic DFlash2-7, prefix cache, tool & reasoning parsers)
# NVFP4 (4×16GB or 4×32GB):
vllm serve /models/Qwen4-35B-A3B-NVFP4 \
  --spec-model /models/Qwen4-35B-A3B-DFlash2 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code

# Native FP8 (recommended on 4×32GB, ~12.4 GiB weights/rank, same zero-config UX):
vllm serve /models/Qwen4-35B-A3B-FP8 \
  --spec-model /models/Qwen4-35B-A3B-DFlash2 \
  --served-model-name Qwen4-35B-A3B-FP8 \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code
```

<details>
<summary>Explicit equivalent flags (4×32GB 256K profile)</summary>

```bash
vllm serve /models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --tensor-parallel-size 4 \
  --dtype half \
  --max-model-len 262144 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --attention-backend FLASH_ATTN_V100 \
  --block-size 1024 \
  --mamba-block-size 1024 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --partial-prefix-cache \
  --enable-prompt-tokens-details \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"video": 0, "audio": 0}' \
  --speculative-config '{"method": "dflash", "model": "/models/Qwen4-35B-A3B-DFlash2", "num_speculative_tokens": 7, "kv_cache_dtype": "float16", "attention_backend": "FLASH_ATTN_V100", "draft_sample_method": "probabilistic", "enforce_eager": false}' \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code
```

</details>

## Qwen4 with Docker

The v1.6.0 Docker bundle supports the `qwen4-35b`, `qwen4-35b-dflash2`, `27b`, `27b-mtp`, `flashnext` and `inkling2` presets and defaults to `MAX_NUM_SEQS=8`.

```bash
tar -xzf 1cat-vllm-1.6.0-docker.tar.gz
docker build -t 1cat/vllm-v100:1.6.0 1cat-vllm-1.6.0-docker
docker run -d --name vllm-qwen4-35b \
  --runtime=nvidia --gpus all --network host --ipc=host --ulimit memlock=-1 \
  -e MODEL=qwen4-35b -e MAX_NUM_SEQS=8 -e PORT=8000 \
  -v /data/models:/models:ro -v vllm-cache-160:/cache \
  1cat/vllm-v100:1.6.0
```

---

# ▶ Qwen3.8-27B-NVFP4 + DFlash2

## Example TP4 + E4M3 Serving Command

The explicit launch below follows the published DFlash2 profile, including image admission and the thinking default. Download the target and pinned draft to the two local model directories. The target uses E4M3 KV, and the draft uses `auto` with FP16 compute. DFlash2 proposes seven tokens and uses probabilistic draft sampling.

```bash
vllm serve /models/Qwen3.8-27B-NVFP4 --served-model-name qwen3.8-27b-dflash2 \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --dtype half \
  --kv-cache-dtype fp8_e4m3 --attention-backend FLASH_ATTN_V100 \
  --max-model-len 262144 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --gpu-memory-utilization 0.83 --enable-prefix-caching --partial-prefix-cache \
  --mamba-cache-mode align --block-size 2048 --mamba-block-size 2048 \
  --prefix-cache-retention-interval 8192 --mixed-prefill-step-latency-ms 0 \
  --enable-prompt-tokens-details --limit-mm-per-prompt '{"video":0,"audio":0}' \
  --trust-remote-code --seed 0 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":true}' \
  --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2","revision":"dedf8df68adfb1afeaf7b7480c0a0243108177b4","num_speculative_tokens":7,"kv_cache_dtype":"auto","attention_backend":"FLASH_ATTN_V100","draft_sample_method":"probabilistic","enforce_eager":false}'
```

The wheel's bundled helper uses the same core TP, KV, context and DFlash2 settings. It downloads the pinned draft when `--draft` is omitted. Its packaged defaults include a text-only multimodal limit and thinking disabled. Use the explicit command above to reproduce the release example's frontend settings. [Profile source](vllm/sm70_profiles/qwen38_27b_nvfp4_dflash2.json) · [Launcher source](scripts/serve_qwen38_27b_nvfp4_v100.sh)

```bash
serve_qwen38_27b_nvfp4_v100.sh /models/Qwen3.8-27B-NVFP4 --port 8000
python -m vllm.sm70_profiles show qwen38_27b_nvfp4_dflash2 --json
curl --fail http://127.0.0.1:8000/v1/sm70/acceleration
```

The acceleration endpoint reports configured capabilities, loaded kernel instances and fallback reasons where available. Match runtime route logs to the request shape when checking which path ran. [Acceleration diagnostics](vllm/sm70_profiles/acceleration.py)

---

# ▶ Qwen3.8-27B-NVFP4 + Native MTP4

Use a 27B NVFP4 checkpoint with its MTP head. The release command selects four greedy draft tokens using the target checkpoint and takes the default hybrid prefix geometry from the runtime. The shared accelerated verifier selects a compatible route by local shard layout and dtype. [MTP runtime](https://github.com/1CatAI/1Cat-vLLM/pull/1491) · [Prefix defaults](https://github.com/1CatAI/1Cat-vLLM/pull/1492)

```bash
vllm serve /models/Qwen3.8-27B-NVFP4 --served-model-name qwen3.8-27b-mtp \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --dtype half \
  --kv-cache-dtype fp8_e4m3 --attention-backend FLASH_ATTN_V100 \
  --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.83 --enable-prefix-caching \
  --mixed-prefill-step-latency-ms 0 --trust-remote-code \
  --limit-mm-per-prompt '{"video":0,"audio":0}' --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

---

# ▶ Flash-Next NVFP4 + MTP5

The four-card launcher uses an 8192-token prefill budget, eight sequences and greedy MTP5. It uses FP16 attention KV, INT8 QSA history in pinned host RAM and FP32 Mamba SSM state. The example uses the MTP layers in the target checkpoint. Pass `--draft /models/Qwen3.8-Flash-Next-mtp` to use a separate compatible draft. [Launcher source](scripts/serve_flash_next_nvfp4_v100.sh) · [Checkpoint card](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) · [Release launch profiles](http://156.226.174.161:48152/1.5.5/)

```bash
serve_flash_next_nvfp4_v100.sh /models/Qwen3.8-Flash-Next-NVFP4 \
  --served-model-name qwen3.8-flash-next-nvfp4 --host 127.0.0.1 --port 8000 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --trust-remote-code --seed 0 --default-chat-template-kwargs '{"enable_thinking":false}'
```

## OpenAI and Anthropic API Examples

Start one profile on port 8000. Set `model` to the `--served-model-name` used at launch. These examples target the 27B MTP4 command. When the server has `--api-key` configured, include `-H "Authorization: Bearer $VLLM_API_KEY"` and set the client-side variable to that key.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail-with-body -sN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-mtp","messages":[{"role":"user","content":"Explain prefix caching in two sentences."}],"max_tokens":256,"temperature":0,"stream":true}'
```

```bash
curl --fail-with-body -sN http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen3.8-27b-mtp","messages":[{"role":"user","content":"Explain prefix caching in two sentences."}],"max_tokens":256,"temperature":0,"stream":true}'
```

The Anthropic-compatible Messages API includes `POST /v1/messages/count_tokens` and `HEAD` on both Messages paths for liveness. `GET /health` checks engine readiness. The release also updates `message_start`, measured cache usage, streaming tool calls and reasoning-token accounting. [Anthropic routes](vllm/entrypoints/anthropic/api_router.py) · [Cache accounting #1436](https://github.com/1CatAI/1Cat-vLLM/pull/1436) · [SSE #1440](https://github.com/1CatAI/1Cat-vLLM/pull/1440) · [Tool and reasoning usage #1443](https://github.com/1CatAI/1Cat-vLLM/pull/1443)

---

<a id="build-from-source"></a>

# 🔨 Build From Source

On Linux x86_64 with the CUDA 12.8 Toolkit, matching C++ build tools and `uv`, check out the release tag and target SM70. Use the same source revision for the Python runtime and bundled native extensions.

```bash
git clone --branch v1.6.0 https://github.com/1CatAI/1Cat-vLLM.git
cd 1Cat-vLLM
uv venv --python 3.12 .venv
source .venv/bin/activate
export TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_CUDA_ARCHITECTURES=70
uv pip install -e . --torch-backend=cu128
```

The architecture variables are build-time inputs. See the [CUDA build requirements](requirements/build/cuda.txt) and [source installation guide](docs/getting_started/installation/gpu.cuda.inc.md) for the existing-Torch workflow and build dependencies.

---

<a id="benchmarking-policy"></a>

# 📐 Benchmarking Policy

1Cat-LLM intentionally separates:

```text
kernel latency
operator throughput
Attention useful TFLOP/s
prefill tok/s
target-only pure decode
speculative pure decode
streaming decode
endpoint throughput
task-quality score
PPL / distribution checks
```

A benchmark claim is most useful when it retains:

- exact model/checkpoint;
- GPU type/count;
- TP/PP topology;
- context and output length;
- batch size;
- KV dtype;
- quantization route;
- CUDA Graph mode;
- prefix-cache state;
- sampling contract;
- speculative method;
- acceptance length;
- quality result;
- whether the result is measured or projected.

## Benchmark and Regression Tools

- [DFlash2 concurrent API benchmark](benchmarks/benchmark_dflash2_concurrent_rounds.py) captures a shared streaming window at a fixed output length, using 8192- or 32768-token prompt fixtures. It exposes temperature, top-p, top-k and seed settings.
- [Flash-Next MTP4 round benchmark](benchmarks/benchmark_sm70_mtp4_round.py) measures complete rounds at a fixed 8K input and supports natural-prompt fixtures.
- [Qwen quality runner](benchmarks/benchmark_sm70_qwen38_quality.py) supports explicit case manifests, timing and output-health checks. [DeepSeek native client](benchmarks/deepseek_v41/native/bench_client.py) uses server counters for emitted and accepted tokens per round.

The v1.5.3 release report publishes summary tables. The tagged benchmark tools have their own inputs and timing windows. The report does not include the exact fixture manifest or a complete replay command for its published matrix.

This README follows that policy wherever the underlying PR retained enough information.

---

# 🛡️ Promotion Policy

A fast path is not promoted solely because a microbenchmark is faster.

Depending on the arithmetic change, promotion may require:

- bitwise operator equality;
- bounded numerical error;
- CUDA Graph replay stability;
- same-contract endpoint speed;
- dataset quality;
- natural-stop / output-health checks;
- PPL / logprob distribution checks;
- explicit rollback;
- structural/runtime admission rather than hard-coded model identity.

An open or Draft PR is not a merged feature. A merged PR may also retain rejected experiments alongside its accepted implementation; merge status does not qualify every number in its history.

The early ≈79 TFLOP/s Attention candidate is a good example: its historical 256K quality failure does not qualify that arithmetic as a production default. Later repaired FP32 routes were merged separately. The original 79T number remains historical; the later full-FP32 measurements keep their own precision and validation contracts.

## v1.5.3 Runtime Changes

- **Native MTP and grouped verification.** Shared TP2/TP4 dispatch covers qualified NVFP4 and FP8 Qwen shards. MTP4 q5 uses the newer grouped path. DFlash2 q6–q8 keeps the 48-row E4M3 kernel for eligible shapes. [#1472](https://github.com/1CatAI/1Cat-vLLM/pull/1472) · [#1478](https://github.com/1CatAI/1Cat-vLLM/pull/1478) · [#1491](https://github.com/1CatAI/1Cat-vLLM/pull/1491) · [#1505](https://github.com/1CatAI/1Cat-vLLM/pull/1505)
- **Hybrid prefix cache.** The default geometry uses 2048-token KV/Mamba blocks and partial prefix snapshots on admitted paths. Periodic retention defaults to 8192 where supported and is disabled with authoritative QSA host KV to preserve tail checkpoints. Explicit cache choices take precedence. Pool-capacity checks cover snapshot and hit paths. [#1401](https://github.com/1CatAI/1Cat-vLLM/pull/1401) · [#1492](https://github.com/1CatAI/1Cat-vLLM/pull/1492) · [#1500](https://github.com/1CatAI/1Cat-vLLM/pull/1500)
- **Startup and request stability.** MRV2 warmup respects bounded host-KV state pools, image encoder state survives until speculative tokens are confirmed, and CUDA capability checks are traceable during compilation. [#1493](https://github.com/1CatAI/1Cat-vLLM/pull/1493) · [#1494](https://github.com/1CatAI/1Cat-vLLM/pull/1494) · [#1498](https://github.com/1CatAI/1Cat-vLLM/pull/1498)

## Known Limitations (v1.5.3 Profiles)

- **Flash-Next startup and short prefixes.** Set `--max-num-seqs 8` with the 256K recipe. Bare `vllm serve` may select 256 sequence slots and exhaust the Mamba state pool. The preset reuses prefix blocks at a 2048-token granularity and 250K follow-up TTFT reached **4.58 s** in the release test.
- **Concurrency and capacity.** Eight sequence slots is the configured limit of the three single-node release profiles. The 27B DFlash2 profile reserves activation memory for images and reports KV capacity equivalent to about five 262144-token contexts. Full-length requests are also constrained by recurrent state and the live prompt-plus-output budget. Flash-Next 64K C8 is absent from the published benchmark matrix. Long incoming prefills can briefly delay active decode.
- **Non-greedy sampling.** At 8K C1 the measured step cost rises by about 2.7 ms for 27B MTP4 and 3.5 ms for Flash-Next at temperature 0.6 versus greedy. A fresh engine can take roughly three extra seconds on its first nonzero-temperature request while the sampling kernel compiles.
- **Hardware and precision.** The release matrix covers the 32GB V100 topology above. Checkpoints without compatible MTP weights need another decode configuration. E4M3, FP16 and E5M2 KV paths have different admission and memory contracts.

[Released limitations](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.3) · [Measured TTFT and decode](http://156.226.174.161:48152/1.5.3/#data)

## Open Follow-ups at This Snapshot

| PR | Reported scope |
| --- | --- |
| [#1508](https://github.com/1CatAI/1Cat-vLLM/pull/1508) · [#1507](https://github.com/1CatAI/1Cat-vLLM/pull/1507) | Engine FP8 policy for fused GDN verification and bias in SM70 Marlin |
| [#1506](https://github.com/1CatAI/1Cat-vLLM/pull/1506) · [#1504](https://github.com/1CatAI/1Cat-vLLM/pull/1504) | SM70 regression test maintenance and compile-safe capability cleanup |
| [#1503](https://github.com/1CatAI/1Cat-vLLM/pull/1503) · [#1502](https://github.com/1CatAI/1Cat-vLLM/pull/1502) · [#1501](https://github.com/1CatAI/1Cat-vLLM/pull/1501) | Triton sampling cutoffs, cold-warmup CUDA stack, compiled Flash-Next MTP context |
| [#1497](https://github.com/1CatAI/1Cat-vLLM/pull/1497) · [#1495](https://github.com/1CatAI/1Cat-vLLM/pull/1495) · [#1486](https://github.com/1CatAI/1Cat-vLLM/pull/1486) | Cache-drift recovery, alternative tool parsing and tiered KV retention |
| [#1488](https://github.com/1CatAI/1Cat-vLLM/pull/1488) · [#1271](https://github.com/1CatAI/1Cat-vLLM/pull/1271) | Another community 8×V100 DeepSeek profile and Gemma-4 D=512 support |

These proposals were open at the November 14, 2026 audit snapshot. The release index lists merged work. [Open PRs](https://github.com/1CatAI/1Cat-vLLM/pulls) · [Release PR index](https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.3/PR_INDEX.md)

---

# 🧱 Runtime, Not Just Kernels

1Cat-LLM includes work across the whole serving path:

- FlashAttention-V100;
- paged KV utilities;
- FP8 KV bridges;
- QSA sparse Attention;
- FlashQLA / GDN;
- TurboMind SM70 quantized kernels;
- grouped MoE;
- MTP;
- DFlash2;
- CUDA Graph;
- prefix cache;
- hybrid Mamba state;
- custom all-reduce;
- sampling;
- tool calling;
- reasoning parser;
- structured output;
- standalone GGUF loading and mixed-format projection preparation;
- capability-based kernel selection and loaded-kernel diagnostics;
- mixed-prefill scheduling and hybrid prefix replay;
- device / pinned-host / disk PLE storage;
- native image / audio / video jobs;
- wheel / RPATH / ABI packaging.

A fast kernel is only useful if the full model and serving API can use it correctly.

---

# 💾 More Room for the Model and Its Context

Recent work also reduces resident weights, scale copies, graph scratch and loading peaks. Representative PR measurements, **per GPU**, include:

| Change | Recorded result | Scope |
|---|---|---|
| Shared weights / codes / scales | Model allocation **10.07 → 6.47 GiB**; available KV budget **10.57 → 12.68 GiB** | [#671](https://github.com/1CatAI/1Cat-vLLM/pull/671) · QUASAR NVFP4 / TP4 / DFlash2 q7 / E4M3 target KV |
| Shared graph scratch / draft snapshots | Non-KV active memory: TP2 **17.117 → 15.146 GiB**, TP4 **10.225 → 8.794 GiB** | [#677](https://github.com/1CatAI/1Cat-vLLM/pull/677) · recorded default ON/OFF comparison |
| Reused compiled subgraphs | First startup **271.26 s**, matching-config restart **95.30 s** | [v1.5.1](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.1) · two historical observations within v1.5.1 |

The memory records use V100-SXM2-32GB, CUDA 12.8 / Torch 2.10, FP16 compute/draft KV, 262144 context, 8192-token prefill and CUDA Graphs. #671 uses 32 sequence slots / memory .85; #677 uses 32 slots / memory .90. The savings overlap and must not be added. Automatic KV allocation can consume the recovered space, so total NVML usage need not fall by the same amount. Restart caching still loads weights and captures CUDA graphs; it does not make startup free.

Local tensor geometry now also admits qualified **TP1 / TP2** paths. [#666](https://github.com/1CatAI/1Cat-vLLM/pull/666) records target-only 27B NVFP4 checks at **TP1 64K** and **TP2 256K** on 32GB cards. These are bounded capability checks, not a claim that the TP4 DFlash2 release recipe fits unchanged on one card. Higher client concurrency can queue behind the actual resident capacity.

---

# 🧭 Project Direction

1Cat-LLM focuses on a simple question:

> **How much modern LLM inference performance is still hidden inside Volta if the software stack is redesigned instead of abandoned?**

Current directions include:

- further long-context Attention work;
- lower DFlash2 verifier cost;
- higher-acceptance speculative execution;
- sparse Attention;
- modern quantization formats on SM70;
- fused decode hot paths;
- MoE routing and grouped GEMM;
- broader GGUF model-quality and serving qualification;
- mixed-load latency, cache reuse and memory headroom;
- multi-model SM70 support;
- stable wheel/release packaging.

---

# 💬 Community

Join the **1Cat-LLM Open-Source Community** via WeChat (**`YM_isi`**) or [Discord (`discord.gg/S5gQ4HBpp`)](https://discord.gg/S5gQ4HBpp). Both QR codes and details are at the [top of this page](#community).

---

<a id="acknowledgements"></a>

# ❤️ Acknowledgements

1Cat-LLM builds on the work of the broader open-source inference ecosystem, including vLLM, NVIDIA CUDA, FlashAttention, CUTLASS/TurboMind-related kernels, model authors, quantization projects, and contributors whose work is referenced in individual PRs and source files.

- [vLLM](https://github.com/vllm-project/vllm)
- [lmdeploy / TurboMind](https://github.com/InternLM/lmdeploy)
- [flash-attention-v100](https://github.com/ai-bond/flash-attention-v100)
- [marlin_v100](https://github.com/zhinianqin/marlin_v100)
- [v100-skinny](https://github.com/dnv2003/v100-skinny) — QPN quadpair-N `m8n8k4` decode layout behind the SM70 QPN2 / QPN4 / QPN8 and MXFP4-QPN kernels (MIT; notice retained in `csrc/sm70_turbomind/ops/LICENSE.v100-skinny`)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the vllm-gguf-plugin bridge — pinned GGUF source provenance is recorded in the [source manifest](csrc/quantization/gguf_upstream/source_manifest.json), with notices retained in the source and wheel.

Special thanks to [@yangzhuxinyzx](https://github.com/yangzhuxinyzx) and `@1CatTCat` for their outstanding contributions to the continued evolution and performance breakthroughs of **1Cat-LLM**.

Where external implementations or algorithms are adapted, provenance and license information should be preserved in the corresponding source and PR history.

---

# License

Please refer to the repository license and the licenses of bundled or adapted third-party components.
