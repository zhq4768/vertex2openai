# Vertex2OpenAI 酒馆维护分支

`tavern` 分支基于 [bad-woman/vertex2openai 3568634](https://github.com/bad-woman/vertex2openai/commit/35686340e5dbdd9ebeaeca8d7d3066368ce1e159)，保留原项目的 MIT 许可。日常用这个分支维护酒馆改动，`main` 可用于同步上游。

## Express 真流式续接

有可安全接续的 Google 检查点时，代理以原请求、原凭证和检查点续接。若流中途收到 503，且没有检查点或检查点之后已经输出了内容，符合条件的单正文工具请求会等待退避后，把已交付正文作为前文发起新的一段。客户端继续接收同一条回复，接缝处去除可确认的重叠。这个分支会先关闭失败的上游流，再发下一段。

在「模型参数 → 全局基础设施设置 → 重试与跨通道容灾」可设置 Express 续传重试次数、首次等待和正文续写单段上限。重试次数为 0 时不尝试 503 恢复，上游提示等待超过 300 秒时会结束并报告错误。达到分段次数或预算上限，或者当前段没有新增正文时也会结束。单段上限默认为 32,768，范围为 1,024–65,536，只应用于追加前文的新请求。

展开「最近调用记录」，可查看各段的上游结束原因、实际预算和已回传用量。上游没有提供数字时，记录会标明缺失。追加前文会重发上下文，可能增加用量。

## 对照上游

- [bad-woman/vertex2openai 349cb78](https://github.com/bad-woman/vertex2openai/commit/349cb786df1e082c046bf868664046f7cecf4b89) 已重构控制台、调用追踪和错误模块。迁移到新版时需逐项移植续接状态和设置接口，当前分支基于已验证的旧结构。
- [ken050210/vertex-streaming-anti-truncation 4668b06](https://github.com/ken050210/vertex-streaming-anti-truncation/commit/4668b061def4e4738c328b668947cd04a08f5045) 在区域重试前处理旧响应的关闭，并区分生成失败、网络阶段和结束状态。本分支在同一 Express 路径上沿用响应关闭后再重试的顺序，并把中途 503 和退出原因写进分段诊断。参考项目的服务账号区域切换属于网关或 SillyTavern 服务端路径。

## 验证

安装 `app/requirements.txt` 中的依赖后，从仓库根目录执行 `python -m unittest discover -s tests -p test_stream_delivery.py`。测试用模拟响应验证 503 后按正文接力、关闭重试、超长等待提示、同一检查点重试以及分段用量。Windows 下测试需要本机回环套接字来初始化 `asyncio`。
