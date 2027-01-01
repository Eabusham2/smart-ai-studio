# Smart AI Studio privacy policy

Last updated: December 31, 2026

Smart AI Studio runs AI models on your own computer and keeps your chats there. It has no account, analytics, ads or crash reporting. The developer, Eabusham2, does not receive your chats, files or prompts from the app.

Some features connect to the internet. They are listed below, with what each one sends.

## What Smart AI Studio stores

- your chats, system prompts and the files you attach
- saved memories, and facts you ask it to remember
- what a model has learned from your chats, documents and media, saved as learned model data
- images, audio, video and other files it creates for you
- settings, downloaded models and diagnostic logs

Any of these can contain personal information if you put it in a chat or file. The app uses them only to answer you, keep your history and learn when learning is on.

## Where it is kept

- **Windows and Linux:** the `data` folder inside the app's folder.
- **macOS:** a `SmartAI_Data` folder next to the app, or `~/.smartai`.
- **Files it creates:** the workspace folder you choose.
- **Models:** the data folder, or the Hugging Face cache in your user folder.

This data is not separately encrypted, so protect your computer account and your backups.

## When it connects to the internet

**Updates.** The app asks GitHub for the latest version shortly after it starts and then every 6 hours. You choose whether to install an update.

**Models and runtimes.** Models you choose to download come from Hugging Face. Some features download supporting software from GitHub, PyTorch or other public download sites. If you have signed in to Hugging Face on your computer, its download library may use that sign-in.

**Web search and web pages.** Searches go to DuckDuckGo, and opening a page contacts that website. This happens when you use a web or learning command, and the model can also decide to search or open a page while it answers. Search words can come from your chat.

**Model servers you connect.** If you select a model that runs on another server, the app sends your prompts and the chat context to the address you entered.

Each service you contact also sees ordinary connection details such as your IP address, and handles information under its own privacy policy.

## Tools on your computer

The model can use built-in tools while it answers. They can read, search, create and change files, run terminal commands and Python code, and read system information and saved chats. Results go to the model on your computer, or to the model server you connected. A terminal command or Python code can also use the internet. Keep private files out of the workspace if you don't want the model to read them, and review what it does.

## The local API server

**API Server** is off until you start it. By default, only programs on the same computer can reach it. Opening it to other devices requires an API key. Programs you connect can send prompts and receive replies, and they handle that information under their own policies.

## Sharing

Smart AI Studio does not sell your information. Chats and files leave your computer only through the features above, or when you export and share them yourself.

## Keeping and deleting

Your data stays until you delete it. Clearing a chat removes its saved messages. Saved memories, and anything a model has already learned from that chat, remain.

To delete everything, close the app and delete its data folder, any files it created in your workspace, and the downloaded models. Uninstalling through a package manager can leave the data folder in place.

## Changes and questions

Changes to this policy are published on this page with a new date. For questions, open an issue at https://github.com/Eabusham2/smart-ai-studio/issues. Issues are public, so leave private information out of them.
