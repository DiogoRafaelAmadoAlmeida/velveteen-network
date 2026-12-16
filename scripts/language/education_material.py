"""Prepare the two independent public development holdouts. No network access."""
import argparse
from pathlib import Path

from velveteen.dataset import prepare_dataset

READING = [
    "At sunset the last ferry had already left. The brothers slept in a room above the bakery and took the first crossing the next morning.",
    "The painter put her ladder away when it began to rain. A wet wall would not hold the fresh paint.",
    "In the garden a small bird was calling. Its song was so clear that the children stopped their game to listen.",
    "The dog followed a trail into the woods. At the end of the trail there was a cottage with a yellow door and a single round window.",
    "A woman at the market held out a bunch of grapes. She wanted to trade them for a loaf of bread, but the baker had gone home.",
    "It had been a long journey and the children were very tired. As soon as they reached the house they went upstairs and fell asleep.",
    "In the middle of the night there was a knock at the door. The man lit a lamp and went down to see who was there.",
    "There was no smile on his face as he came into the room. He took the letter from his pocket and laid it on the table.",
    "She had never seen such a beautiful sight in her life. A hundred small boats were coming up the river with their white sails spread.",
    "The boy said that he would like to go with them. His mother told him to put on his boots and take a piece of bread for the journey.",
]
KNOWLEDGE = [
    "A thermometer measures temperature. When a room becomes warmer, the reading on a thermometer in that room will usually rise.",
    "Most plants use the energy of sunlight to make food. They need water and carbon dioxide for this process.",
    "A map can help us find a route. A scale tells us how a distance on the page corresponds to the distance on the ground.",
    "A square has four equal sides. Its four corners are right angles. A rectangle need not have four equal sides.",
    "A question asks for information. The subject of a sentence often tells us who is doing something, and the verb tells us what happens.",
    "When we divide twelve apples equally among three people, each person receives four apples. There are no apples left over.",
    "Sound travels through the air in waves. We see a flash of lightning before we hear thunder because light travels much faster than sound.",
    "The Earth turns on its axis. As it turns, different parts of its surface face the sun. This is why we have day and night.",
    "A dictionary helps a reader find the meanings of words. Many dictionaries also give an example of how to use a word in a sentence.",
    "The water in a lake can evaporate. Water vapour in the air can cool and form drops, which may fall to the ground as rain.",
]


def prepare(root):
    paths = []
    for name, rows in (("reading", READING), ("knowledge", KNOWLEDGE)):
        root.mkdir(parents=True, exist_ok=True)
        path = root / name
        source = path.with_suffix(".txt")
        source.write_text("\n\n".join(rows))
        prepare_dataset(source, path, f"Original Velveteen {name} evaluation v1", "MIT", validation_fraction=0.8)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
