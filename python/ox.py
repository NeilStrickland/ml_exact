# Here we build a model to play noughts and crosses
# Eventually we hope to do this by Reinforcement Learning, but
# code for that does not work properly yet.  Instead we have
# coded the usual algorithm and trained a model to mimic that.

# We effectively treat the board as a linear array of 9 cells.
# Each game position is represented as an array of shape (9, 2)
# with a 1 in position (i, 0) if there is an O in position i,
# and a 1 in position (i, 1) if there is an X in position i.
# Player 0 plays Os and player 1 plays Xs.

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

from re import I
import keras
import numpy as np
import numbers
from IPython.display import display, HTML
from itertools import combinations

class  OXBoard:
    """
    An instance of this class represents a board for the game of 
    noughts and crosses, in which some moves may have been played.
    The game state is represented as an array of shape (9, 2) with 
    a 1 in position (i, 0) if there is an O in position i, and a
    1 in position (i, 1) if there is an X in position i.
    """

    # The array below encodes the rules which determine when a 
    # player has won.  For example, wins[0] has 1s in positions 
    # 0, 3 and 6, indicating that a player has won if they 
    # have counters in positions 0, 3 and 6.
    wins = np.array([
        [1, 0, 0, 1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1, 0, 0, 1],
        [1, 1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 1, 0, 1, 0, 1, 0, 0]
    ])

    # corners[i] is 1 iff position i is a corner of the board
    # edges[i] is 1 iff position i is the middle of one edge of the board
    corners = np.array([1, 0, 1, 0, 0, 0, 1, 0, 1])
    edges   = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])

    # opposite[i] is the position opposite position i
    opposite = [8, 7, 6, 5, 4, 3, 2, 1, 0]

    # ee[i] is the vector of length 9 with a single 1 in position i
    # eee[i, j] is the array of shape (9, 2) with a single 1 in position (i, j)
    ee = np.eye(9)
    eee = np.zeros((9, 2, 9, 2))
    i, j = 0, 0
    for i in range(9):
        for j in range(2):
            eee[i, j, i, j] = 1
    del i, j

    optimal_strategy = None

    twist_perms = np.array([
     [0,1,2,3,4,5,6,7,8],
     [6,3,0,7,4,1,8,5,2],
     [8,7,6,5,4,3,2,1,0],
     [2,5,8,1,4,7,0,3,6],
     [6,7,8,3,4,5,0,1,2],
     [0,3,6,1,4,7,2,5,8],
     [2,1,0,5,4,3,8,7,6],
     [8,5,2,7,4,1,6,3,0],
    ], dtype=np.int32)

    untwist_perms = twist_perms[[0,3,2,1,4,5,6,7]]

    def __init__(self, state=None):
        if state is None:
            self.state = np.zeros((9, 2), dtype=np.int32)
        else:
            self.state = state

    def __key__(self):
        return tuple(int(i) for i in self.state.flatten())

    def __hash__(self):
        return hash(self.__key__())

    def __eq__(self, other):
        return self.__key__() == other.__key__()
    
    def stage(self):
        """
        Returns the number of moves which have been played in the current game state.
        """
        return int(self.state.sum())

    def next_player(self):
        """
        Returns the player whose turn it is to play next in the current game state.
        """
        return self.stage() % 2
    
    def ascii(self, split=False, numbers=False):
        """
        Returns a string representation of the current game state.
        """
        ss = ['---']
        for j in range(3):
            s = ''
            for i in range(3):
                k = i+3*(2-j)
                t = '.'
                if numbers:
                    t = str(k)
                if self.state[k, 0] == 1: t = 'O'
                if self.state[k, 1] == 1: t = 'X'
                s = s + t
            ss.append(s)
        ss.append('---')
        if split:
            return ss
        return '\n'.join(ss)

    def has_wins(self, state=None):
        if state is None:
            state = self.state
        return (OXBoard.wins @ state).max(axis=0) >= 3

    def has_win(self, player=None, state=None):
        """
        Returns True if the specified player has won in the current game state.
        If player is None, returns True if either player has won.
        """
        w = self.has_wins(state)
        if player is None:
            return w[0] or w[1]
        else:
            return w[player]

    def winner(self, state=None):
        """
        Returns 0 if player 0 has won, 1 if player 1 has won, and None if
        neither player has won.
        """
        w = self.has_wins(state)
        if w[0]:
            return 0
        elif w[1]:
            return 1
        else:
            return None
        
    def empty_spots(self):
        """
        Returns a list of the positions which are empty, and so are available 
        to the next player.
        """
        return list(np.arange(9)[self.state.max(axis=1) == 0])

    def near_wins(self, player=0, state=None):
        """
        Returns a list of the positions at which the specified player could 
        play and thereby immediately win.
        """
        if state is None:
            state = self.state
        n = []
        for i in range(9):
            if state[i, 0] == 0 and state[i, 1] == 0:
                if self.has_win(player, state + OXBoard.eee[i, player]):
                    n.append(i)
        return n

    def forks(self, player=0, state=None):
        """
        Returns a list of the positions at which the specified player could
        play and thereby create two near-wins.
        """
        if state is None:
            state = self.state
        f = []
        for i in range(9):
            if state[i, 0] == 0 and state[i, 1] == 0:
                if len(self.near_wins(player, self.state + OXBoard.eee[i, player])) > 1:
                    f.append(i)
        return f

    def add(self, i, player=None, in_place=True):
        if player is None:
            player = self.next_player()
        if in_place:
            self.state[i, player] = 1
            return self
        else:
            s = self.state.copy()
            s[i, player] = 1
            return OXBoard(s)

    def add_o(self, i, in_place=True):
        return self.add(i, player=0, in_place=in_place)

    def add_x(self, i, in_place=True):
        return self.add(i, player=1, in_place=in_place)

    def twist(self, k, in_place=True):
        if in_place:
            self.state = self.state[OXBoard.twist_perms[k]]
            return self
        else:
            return OXBoard(self.state[OXBoard.twist_perms[k]])
        
    def swap(self, in_place=True):
        if in_place:
            self.state = self.state[:, ::-1]
            return self
        else:
            return OXBoard(self.state[:, ::-1].copy())

    @staticmethod
    def from_moves(moves):
        """
        This function expects a list moves = [moves_o, moves_x], where 
        moves_o and moves_x are disjoint lists of distinct board positions.
        It returns and instance of OXBoard with the corresponding game state.
        """
        s = np.zeros((9, 2), dtype=np.int32)
        for i in [0,1]:
            for j in moves[i]:
                s += OXBoard.eee[j, i]
        return OXBoard(s)

    @staticmethod
    def list_all(allow_full=False, allow_won=False):
        boards = []
        m = 10 if allow_full else 9
        for i in range(m):
            j = (i + 1) // 2
            a = np.array(list(combinations(range(9), i)), dtype=np.int32)
            b = np.array(list(combinations(range(i), j)), dtype=np.int32)
            for x in a:
                for y in b:
                    z = x[y]
                    s = np.zeros((9, 2), dtype=np.int32)
                    s[x, 1] = 1
                    s[z, 1] = 0
                    s[z, 0] = 1
                    B = OXBoard(s)
                    w = B.has_wins()
                    if allow_won:
                        if not (w[0] and w[1]):
                            boards.append(B)
                    else:
                        if not (w[0] or w[1]):
                            boards.append(B)
        return boards

    @staticmethod
    def dataset():
        Bs = OXBoard.list_all()
        x = np.array([B.state for B in Bs], dtype=np.int32)
        P = OptimalPlayer()
        y = []
        e = np.eye(9, dtype=np.int32)
        for B in Bs:
            player = 0 if B.state.sum() % 2 == 0 else 1
            y.append(e[P.play(B, player)])
        y = np.array(y, dtype=np.int32)
        return x, y

    @staticmethod
    def find_optimal_strategy():
        v = dict()
        Bs = sorted(OXBoard.list_all(allow_full=True, allow_won=True), 
                    key=lambda B: -B.stage())

        for B in Bs:
            i = B.next_player()
            w = B.has_wins()
            e = B.empty_spots()
            if w[i]:
                v[B] = (1, None)
            elif w[1 - i]:
                v[B] = (-1, None)
            elif e == []:
                v[B] = (0, None)
            else:
                v0 = (None, None)
                for j in e:
                    v1 = v[B.add(j, in_place=False)]
                    if v0[0] is None or -v1[0] > v0[0]:
                        v0 = (-v1[0], int(j))
                v[B] = v0
        OXBoard.optimal_strategy = v
        return v

class OXPlayer:
    """
    An instance of this class represents a player in the game of 
    noughts and crosses.  The player is specified by a function
    which accepts a game state and returns a board position.
    """

    def preplay(self, board, player=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        e = board.empty_spots()
        if board.has_win() or len(e) == 0:
            return (None, None, None)
        else:
            return (board,player, e)
        
    def play(self, board, player=None):
        raise NotImplementedError("This method should be implemented by subclasses.")
            
class RandomPlayer(OXPlayer):
    """
    A player that makes random moves.
    """

    def play(self, board, player=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        if board.has_win():
            return None
        e = board.empty_spots()
        if len(e) == 0:
            return None
        return np.random.choice(e)

class InputPlayer(OXPlayer):
    """
    A player that prompts the user to enter a move.
    """

    def __init__(self):
        self.handle = None

    def play(self, board, player=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        if player == 0:
            s = 'O'
        else:
            s = 'X'
        t = HTML('<pre>' + board.ascii(numbers=True) + '</pre>')
        if self.handle is None:
            self.handle = display("", display_id=True)
        if self.handle is not None:
            self.handle.update(t)
        prompt = 'Enter position (0-8) for next ' + s + ': '
        i = input(prompt)
        try:
            i = int(i)
        except ValueError:
            return None
        if i < 0 or i > 8:
            i = None
        return i
    
class AlgorithmPlayer(OXPlayer):
    """
    A player that follows a well-known algorithm.  I think the claim
    is that this algorithm never loses, but it sometimes draws when
    it could win.  I think that this is a correct implementation 
    of the strategy described at 
    https://en.wikipedia.org/wiki/Tic-tac-toe
    """
    
    def play(self, board, player=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        opponent = 1 if player == 0 else 0
        if board.has_win():
            return None
        e = board.empty_spots()
        if len(e) == 0:
            return None
        # If player can win immediately, do so.
        n0 = board.near_wins(player=player)
        if len(n0) > 0: return n0[0]
        # If opponent can win immediately, block them.
        n1 = board.near_wins(player=opponent)
        if len(n1) > 0: return n1[0]
        # If player can create a fork, do so.
        f0 = board.forks(player=player)
        if len(f0) > 0: return f0[0]
        # If opponent has precisely one fork, block it.
        f1 = board.forks(player=opponent)
        if len(f1) == 1: return f1[0]
        # Now suppose that the opponent has more than one fork.  For
        # each such fork, consider what happens if player plays there.
        # If that move creates a near-win for player and a fork for 
        # the opponent, play there.
        for i in f1:
            s0 = board.state + OXBoard.eee[i, player]
            if (len(board.near_wins(player=player, state=s0)) > 0 and 
                len(board.forks(player=opponent, state=s0)) > 0):
                return i
        # Play at the centre if it is free.
        if board.state[4, 0] == 0 and board.state[4, 1] == 0: return 4
        # If there is a free corner and opponent has played in the
        # opposite corner, play there.
        for i in [0, 2, 6, 8]:
            if (board.state[i, 0] == 0 and board.state[i, 1] == 0 and 
                board.state[OXBoard.opposite[i], opponent] == 1):
                return i            
        # If there is a free corner, play there.
        for i in [0, 2, 6, 8]:
            if board.state[i, 0] == 0 and board.state[i, 1] == 0:
                return i
        # If there is a free edge, play there.
        for i in [1, 3, 5, 7]:
            if board.state[i, 0] == 0 and board.state[i, 1] == 0:
                return i
        return None

class OptimalPlayer(OXPlayer):
    """
    A player that follows the optimal strategy.
    """

    def __init__(self):
        if OXBoard.optimal_strategy is None:
            OXBoard.find_optimal_strategy()
        self.strategy = OXBoard.optimal_strategy

    def play(self, board, player=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        if board.has_win():
            return None
        e = board.empty_spots()
        if len(e) == 0 or self.strategy is None:
            return None
        v = self.strategy[board]
        return v[1]
    
class ModelPlayer(OXPlayer):
    """
    A player that uses a trained model to make moves.
    """

    def __init__(self, model, force_legal=False, random=False):
        self.model = model
        self.force_legal = force_legal
        self.random = random

    def play(self, board, player=None, force_legal=None, random=None):
        if player is None:
            player = 0 if board.state.sum() % 2 == 0 else 1
        if force_legal is None:
            force_legal = self.force_legal
        if random is None:
            random = self.random
        if board.has_win():
            return None
        e = board.empty_spots()
        if len(e) == 0:
            return None
        x = np.expand_dims(board.state, axis=0)
        y = self.model.predict(x, verbose=0)[0].reshape((9,))
        y_min = y.min()
        if force_legal:
            for i in range(9):
                if i not in e:
                    y[i] = y_min - 1000
        if random:
            i = keras.random.categorical(np.array([y]), 1).numpy()[0, 0] # type: ignore
        else:
            i = y.argmax()
        return i

@keras.saving.register_keras_serializable()
class OXModel(keras.Model):
    def __init__(self, p=20, q=20, r=0.001, **kwargs):
        self.p = p
        self.q = q
        self.r = r
        inp = keras.Input(shape=(9, 2))
        reshape = keras.layers.Reshape((18,))(inp)
        hidden0 = keras.layers.Dense(p, activation='relu')(reshape)
        hidden1 = keras.layers.Dense(q, activation='relu')(hidden0)
        outputs = keras.layers.Dense(9, activation='softmax')(hidden1)

        super().__init__(inputs=inp, outputs=outputs, name="model")
        opt = keras.optimizers.Adam(learning_rate=r)
        self.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

    def get_config(self):
        config = super().get_config()
        config.update({"p": self.p, "q": self.q, "r": self.r})
        return config

    def train_optimal(self, epochs=1000, batch_size=32):
        x, y = OXBoard.dataset()
        self.fit(x, y, epochs=epochs, batch_size=batch_size)

    def model_file(self):
        return f'models/ox_model_{self.p}_{self.q}.keras'
    
    def save(self, filepath=None, overwrite=True, zipped: bool | None = None, **kwargs):
        if self.exact:
            raise ValueError("Exact model should not be saved.")
        if filepath is None:
            filepath = self.model_file()
        super().save(
            filepath=filepath,
            overwrite=overwrite,
            zipped=zipped,
            **kwargs,
        )

    @staticmethod
    def load(p=20, q=20):
        model_file = f'models/ox_model_{p}_{q}.keras'
        return keras.models.load_model(model_file)

class OXGame:
    def __init__(self, player_o, player_x):
        self.players = [player_o, player_x]
        board = OXBoard()
        self.boards = [board]
        self.moves = []
        self.winner = None
        self.win = [False, False]
        self.legal = [True, True]
        n = 0
        last_legal = True
        while True:
            if board.has_win() or len(board.empty_spots()) == 0:
                break
            player = self.players[n % 2]
            move = player.play(board)
            if move is None:
                break
            if not (isinstance(move, numbers.Integral) and int(move) >= 0 and int(move) < 9):
                last_legal = False
                break
            if not (board.state[move, 0] == 0 and board.state[move, 1] == 0):
                last_legal = False
                break
            board.add(move, n % 2)
            self.boards.append(OXBoard(board.state.copy()))
            self.moves.append(move)
            n += 1
        if last_legal:
            w = board.has_wins()
            self.win = [w[0] == 1, w[1] == 1]
            self.winner = board.winner()
        else:
            self.legal[n % 2] = False
            self.winner = 1 - (n % 2)  # The other player wins if the last move was illegal
            self.win[self.winner] = True
        self.last_board = board

    def ascii(self):
        ss = [''] * 5
        for n, board in enumerate(self.boards):
            if n == 0:
                continue
            s = board.ascii(split=True)
            for j in range(5):
                ss[j] = ss[j] + s[j] + ' '
        s = '\n'.join(ss) + '\n'
        if not self.legal[0]:
            s = s + 'X wins by forfeit\n'
        elif not self.legal[1]:
            s = s + 'O wins by forfeit\n'
        elif self.winner is not None:
            s = s + ['O', 'X'][self.winner] + ' wins\n'
        else:
            s = s + 'Draw\n'
        return s

