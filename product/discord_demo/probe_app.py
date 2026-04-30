"""Diagnostic probe: connect with the .env token using only default
intents (no message_content), fetch the application's identity, and
print where to find it in the developer portal."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import discord
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
TOKEN = os.environ.get("DISCORD_TOKEN") or sys.exit("DISCORD_TOKEN not set")


class Probe(discord.Client):
    def __init__(self):
        super().__init__(intents=discord.Intents.default())

    async def on_ready(self):
        try:
            app = await self.application_info()
        except Exception as exc:
            print(f"application_info failed: {exc}")
            await self.close()
            return
        print()
        print("=" * 60)
        print(f"  bot user      : {self.user} (id={self.user.id})")
        print(f"  application   : {app.name}")
        print(f"  application id: {app.id}")
        print(f"  owner         : {app.owner}")
        print(f"  public bot    : {app.bot_public}")
        print()
        print(f"  open this URL in the developer portal to find the")
        print(f"  matching app + Bot page (where Message Content Intent")
        print(f"  is toggled):")
        print(f"    https://discord.com/developers/applications/{app.id}/bot")
        print()
        print(f"  guilds caspar is currently connected to:")
        for g in self.guilds:
            print(f"    - {g.name}  (id={g.id}, members={g.member_count})")
        if not self.guilds:
            print(f"    (none — caspar isn't in any servers)")
        print("=" * 60)
        await self.close()


def main():
    Probe().run(TOKEN, log_handler=None)


if __name__ == "__main__":
    main()
