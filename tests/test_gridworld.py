from src.problems.gridworld import GridWorld


MOVES = {'right': (0, 1), 'left': (0, -1), 'up': (-1, 0), 'down': (1, 0)}
SLIPS = {'right': ('up', 'down'), 'left': ('up', 'down'), 'up': ('right', 'left'), 'down': ('right', 'left')}


def test_every_transition_follows_the_grid():
    states = {eval(state.name): state for state in GridWorld.get_game().states}

    def move(cell, direction):
        target = (cell[0] + MOVES[direction][0], cell[1] + MOVES[direction][1])
        return target if target in states else cell  # Walls and the blocked cell keep the agent in place.

    for cell, state in states.items():
        for action in state.actions:
            intended, *slips = [eval(outcome.to.name) for outcome in action.actions]
            assert intended == move(cell, action.name), (cell, action.name)
            assert sorted(slips) == sorted(move(cell, slip) for slip in SLIPS[action.name]), (cell, action.name)
