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
from plotly import graph_objects as go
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

    # The rows of the array below are permutations of the numbers 0, 1, ..., 8
    # which correspond to the 8 possible rotations and reflections of the board.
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

    # untwist_perms[i] is the inverse of twist_perms[i]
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
        If split is True, returns a list of strings, one for each line.
        If numbers is True, empty squares are labelled with their position number.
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

    def show(self):
        """
        Return a plotly figure showing the current game state.
        """
        fig = go.Figure()
        fig.update_layout(width=300, height=300, margin=dict(l=0, r=0, t=0, b=0))
        fig.update_xaxes(range=[0,3], showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(scaleanchor="x",scaleratio=1, range=[0,3])
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, autorange="reversed")
        fig.add_shape(type="line", x0=0, y0=1, x1=3, y1=1, line_color="black", line_width=3)
        fig.add_shape(type="line", x0=0, y0=2, x1=3, y1=2, line_color="black", line_width=3)
        fig.add_shape(type="line", x0=1, y0=0, x1=1, y1=3, line_color="black", line_width=3)
        fig.add_shape(type="line", x0=2, y0=0, x1=2, y1=3, line_color="black", line_width=3)
        for i in range(3):
           for j in range(3):
               k = i + 3*j
               if self.state[k,0] == 1:
                   fig.add_shape(type="circle", xref="x", yref="y", x0=i+0.2, y0=j+0.2, x1=i+0.8, y1=j+0.8, line_color="red", line_width=3)
               elif self.state[k,1] == 1:
                   fig.add_shape(type="line", x0=i+0.2, y0=j+0.2, x1=i+0.8, y1=j+0.8, line_color="blue", line_width=3)
                   fig.add_shape(type="line", x0=i+0.2, y0=j+0.8, x1=i+0.8, y1=j+0.2, line_color="blue", line_width=3)
        return fig

    def has_wins(self, state=None):
        """
        Returns a boolean array indicating which players have won in 
        the current game state.  (For a valid game state, at most one 
        player can have won.)
        """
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

    def is_finished(self):
        """
        Returns True if the game is finished, i.e. if either player has won
        or if all 9 squares are filled.
        """
        return self.has_win() or self.stage() == 9
    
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
        """
        Add a counter for the specified player at position i.  If in_place is True,
        modifies the current game state and returns self.  If in_place is False,
        returns a new instance of OXBoard with the modified game state.

        If player is None, the next player to play is determined automatically.
        """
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
        """
        Add a counter for player 0 (O) at position i.  If in_place is True,
        modifies the current game state and returns self.  If in_place is False,
        returns a new instance of OXBoard with the modified game state.
        """
        return self.add(i, player=0, in_place=in_place)

    def add_x(self, i, in_place=True):
        """
        Add a counter for player 1 (X) at position i.  If in_place is True,
        modifies the current game state and returns self.  If in_place is False,
        returns a new instance of OXBoard with the modified game state.
        """
        return self.add(i, player=1, in_place=in_place)

    def twist(self, k, in_place=True):
        """
        Twist the current game state by the k-th rotation or reflection of the 
        board. If in_place is True, modifies the current game state and returns 
        self.  If in_place is False, returns a new instance of OXBoard with the 
        modified game state.
        """
        if in_place:
            self.state = self.state[OXBoard.twist_perms[k]]
            return self
        else:
            return OXBoard(self.state[OXBoard.twist_perms[k]])
        
    def swap(self, in_place=True):
        """
        Swap the two players in the current game state.  If in_place is True,
        modifies the current game state and returns self.  If in_place is False,
        returns a new instance of OXBoard with the modified game state.
        """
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
        """
        Returns a list of all possible game states that can arise from
        legal play, with player 0 starting.  If allow_full is True, includes 
        game states in which all 9 squares are filled.  If allow_won is True, 
        includes game states in which one player has won.
        """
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
    def find_optimal_strategy():
        """
        This returns a dictionary v which encodes an optimal strategy for 
        the game of noughts and crosses.  The keys are objects of type 
        OXBoard (but the hash method for OXBoard ensures that equivalent 
        game states are treated as the same key).  The value v[B] is a 
        pair (v, i) where v is the value of the game state B for 
        the current player to play, and i is an optimal move for that player.
        (If B represents a game state in which the board is full or one 
        player has already won, then i is None.)  The value v is 1 if the 
        current player can force a win, -1 if the current player will lose if 
        the opponent plays optimally, and 0 if the game will be drawn if 
        both players play optimally.

        The dictionary is built as follows.  We start by listing all 
        possible game states, in decreasing order of the number of 
        filled squares.  For each state B:
        - If the board is full or one player has already won, then the
          value of B is determined immediately as described above.
        - Otherwise, we consider each possible move i for the current 
          player.  Let B[i] be the game state that would result from 
          playing i.  Because of the way we sorted the game states, we 
          have already computed the value of B[i] for the opponent, 
          and the value for the current player is the negative of that.
          The value of B for the current player is thus the maximum
          over all legal moves i of the negative of the value of B[i] 
          for the opponent.
        """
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

    @staticmethod
    def move_dataset():
        """
        Returns a pair x, y where
        - x is an array of shape (N, 9, 2) whose rows are the game states 
          for all possible legal positions, with player 0 starting.
        - y is an array of shape (N, 9) whose rows are on-hot encoded
          optimal moves for the current player in the corresponding game 
          state, as produced by the find_optimal_strategy method.
        """
        Bs = OXBoard.list_all()
        v = OXBoard.find_optimal_strategy()
        x = np.array([B.state for B in Bs], dtype=np.int32)
        y = []
        e = np.eye(9, dtype=np.int32)
        for B in Bs:
            y.append(e[v[B][1]])
        y = np.array(y, dtype=np.int32)
        return x, y

    @staticmethod
    def value_dataset():
        """
        Returns a pair x, y where
        - x is an array of shape (N, 9, 2) whose rows are the game states 
          for all possible legal positions, with player 0 starting.
        - y is an array of shape (N,) such that y[i] is the value of the 
          game state x[i] for the current player to play, as produced by 
          the find_optimal_strategy method.
        """
        Bs = OXBoard.list_all()
        v = OXBoard.find_optimal_strategy()
        x = np.array([B.state for B in Bs], dtype=np.int32)
        y = []
        for B in Bs:
            y.append(v[B][0])
        y = np.array(y, dtype=np.int32)
        return x, y

    @staticmethod
    def value_move_dataset():
        """
        Returns a triple x, a, y where
        - x is an array of shape (9*N, 9, 2) 
        - a is an array of shape (9*N, 9) whose rows are one-hot moves 
        - Each pair consisting of a game state and a possible move
          occurs as (x[i], a[i]) for some i.  This includes cases in which 
          the move a[i] is not legal for the game state x[i].
        - y is an array of shape (9*N,) such that y[i] is the value of the 
          move a[i] for the current player in game state x[i].  In more 
          detail, if a[i] is illegal then y[i] = -1.  Otherwise, y[i]
          is the negative of the value for the opponent of the game state 
          that would result from playing a[i].
        """
        Bs = OXBoard.list_all()
        v = OXBoard.find_optimal_strategy()
        x = []
        a = []
        y = []
        e = np.eye(9, dtype=np.int32)
        for B in Bs:
            for i in range(9):
                if B.state[i,0] == 0 and B.state[i,1] == 0:
                    B1 = B.add(i, in_place=False)
                    x.append(B.state)
                    a.append(e[i])
                    y.append(-v[B1][0])
                else:
                    x.append(B.state)
                    a.append(e[i])
                    y.append(-1)
        x = np.array(x, dtype=np.float32)
        a = np.array(a, dtype=np.int32)
        y = np.array(y, dtype=np.float32)
        return x, a, y

class OXPlayer:
    """
    An instance of this class represents a player in the game of 
    noughts and crosses.  The player is specified by a function
    which accepts a game state (represented as an instance of OXBoard)
    and returns a board position (an integer from 0 to 8).
    Note that the game state determines which player's turn it is 
    to play next, so we do not have an argument for that.
    """

    def play(self, board):
        raise NotImplementedError("This method should be implemented by subclasses.")
            
class RandomPlayer(OXPlayer):
    """
    A player that makes random moves.
    """

    def play(self, board):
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

    def play(self, board):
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
    
    def play(self, board):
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

    def play(self, board):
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
        """
        model: a keras model which takes an array of shape (1, 9, 2) as input
          and returns an array of shape (1, 9) as output.  The output is 
          interpreted as a probability distribution over the 9 possible moves.

        force_legal: if True, the model output will be used to select from
          the legal moves, ignoring the probabilities for illegal moves.  
          If False, the model output will be used to select from all moves, 
          so illegal moves may be selected.

        random: if True, the model output will be interpreted as a probability
          distribution and a move will be selected randomly according to that
          distribution.  If False, the move with the highest probability will
          be selected.
        """
        self.model = model
        self.force_legal = force_legal
        self.random = random

    def play(self, board, force_legal=None, random=None):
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
        y = self.model.predict_on_batch(x)[0].reshape((9,))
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
    """
    This represents a keras model which takes an array of shape (9, 2) as input
    and returns an array of shape (9,) as output.  The output is interpreted
    as a probability distribution over the 9 possible moves.
    """
    default_sizes = (20, 20)

    def __init__(self, sizes=None, learning_rate=0.001, **kwargs):
        if sizes is None:
            sizes = OXModel.default_sizes
        self.sizes = sizes
        self.learning_rate = learning_rate
        inp = keras.Input(shape=(9, 2))
        x = keras.layers.Reshape((18,))(inp)
        for p in sizes:
            x = keras.layers.Dense(p, activation='relu')(x)
        outputs = keras.layers.Dense(9, activation='softmax')(x)

        super().__init__(inputs=inp, outputs=outputs, name="model")
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
        self.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

    def get_config(self):
        config = super().get_config()
        config.update({"sizes": self.sizes, "learning_rate": self.learning_rate})
        return config

    def train_optimal(self, epochs=1000, batch_size=32):
        x, y = OXBoard.move_dataset()
        self.fit(x, y, epochs=epochs, batch_size=batch_size)

    @staticmethod
    def model_file(sizes):
        file = 'models/ox_model'
        for s in sizes:
            file += f'_{s}'
        file += '.keras' 
        return file
    
    def save(self, filepath=None, overwrite=True, zipped: bool | None = None, **kwargs):
        if filepath is None:
            filepath = OXModel.model_file(self.sizes)
        super().save(
            filepath=filepath,
            overwrite=overwrite,
            zipped=zipped,
            **kwargs,
        )

    @staticmethod
    def load(sizes=None):
        if sizes is None:
            sizes = OXModel.default_sizes
        model_file = OXModel.model_file(sizes)
        return keras.models.load_model(model_file)

@keras.saving.register_keras_serializable()
class OXVModel(keras.Model):
    """
    This represents a keras model which takes an array of shape (9, 2) as input
    and returns an array of shape (9,) as output.  The output is interpreted
    as the vector of values for each of the 9 possible moves: it should 
    be close to +1 for moves which guarantee a win, close to -1 for moves which 
    lead to a loss if the opponent plays optimally (including illegal moves), 
    and close to 0 for moves which lead to a draw.
    """
    default_sizes = (64, 64)

    def __init__(self, sizes=None, learning_rate=0.001, **kwargs):
        if sizes is None:
            sizes = OXVModel.default_sizes
        self.sizes = sizes
        self.learning_rate = learning_rate
        inp = keras.Input(shape=(9, 2))
        x = keras.layers.Reshape((18,))(inp)
        for p in sizes:
            x = keras.layers.Dense(p, activation='relu')(x)
        outputs = keras.layers.Dense(9, activation='linear')(x)
        super().__init__(inputs=inp, outputs=outputs, name="model")
        opt = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
        self.compile(loss=keras.losses.Huber(), optimizer=opt)

    def get_config(self):
        config = super().get_config()
        config.update({"sizes": self.sizes, "learning_rate": self.learning_rate})
        return config

    def train_optimal(self, epochs=1000, batch_size=32):
        x, y = OXBoard.value_dataset()
        self.fit(x, y, epochs=epochs, batch_size=batch_size)

    @staticmethod
    def model_file(sizes):
        file = 'models/oxv_model'
        for s in sizes:
            file += f'_{s}'
        file += '.keras' 
        return file
    
    def save(self, filepath=None, overwrite=True, zipped: bool | None = None, **kwargs):
        if filepath is None:
            filepath = OXVModel.model_file(self.sizes)
        super().save(
            filepath=filepath,
            overwrite=overwrite,
            zipped=zipped,
            **kwargs,
        )

    @staticmethod
    def load(sizes=None, learning_rate=0.001):
        if sizes is None:
            sizes = OXVModel.default_sizes
        model_file = OXVModel.model_file(sizes)
        return keras.models.load_model(model_file)

class OXGame:
    """
    An instance of this class represents a game of noughts and crosses
    which has been played between two players and has finished.  The 
    players are specified by instances of OXPlayer.
    """
    def __init__(self, player_o, player_x):
        """
        player_o : OXPlayer
         The player who plays O (player 0).
        player_x : OXPlayer
         The player who plays X (player 1).

        This constructor plays through the whole game, so the constructed 
        object contains the entire history of the game, including the
        sequence of moves, the sequence of board states, and the winner.
        """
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
        """
        Returns a string representation of the entire game, including the
        sequence of moves, the sequence of board states, and the winner.
        """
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

class OXTrainer:
    """
    This class implements a reinforcement learning trainer for the game of 
    noughts and crosses.  

    - We have a model called self.base_model which accepts an input of shape 
      (9,2) (representing a board state) and produces an output of shape (9,)
      (representing the values of the various possible moves).
    - We have another model called self.target_model which has the same 
      architecture as self.base_model, and initially has the same weights.  
      The core training process only affects self.base_model directly.  
      After every 100 training steps, we copy the weights from 
      self.base_model to self.target_model.  
    - We do some plumbing to create a model called self.training_model which 
      is essentially the same as self.base_model but accepts an additional 
      input of shape (9,) (which will be a one-hot encoding of a possible move) 
      and outputs a scalar (which is the value of that move).  The plumbing 
      is done in such a way that the weights for self.base_model are actually the 
      same objects as the weights for self.training_model, so that fitting 
      self.training_model automatically updates the weights for self.base_model
      (but not the weights for self.target_model)
    - Conceptually, we maintain a buffer of records consisting of a board 
      state and a potential move.  For tensorial efficiency, this is actually 
      organised as a pair of arrays, one of shape (N, 9, 2) and the other of 
      shape (N, 9) (where N = self.capacity)
    - We warm up the training process by playing a number of games randomly
      and entering all the (board state, move) pairs into the buffer.  
    - The training process involves a parameter epsilon.  With the default 
      values, epsilon starts at 1.0 and decreases linearly to 0.1 over the 
      first 2000 training steps, and remains at 0.1 thereafter.
    - At each training step, we play a game.  Each move is played randomly
      with probability epsilon, otherwise we use self.base_model to calculate
      values for all possible moves and select the move with the highest value.  
      Each (board state, move) pair is entered into the buffer.
    - After playing each game, we do some training on self.training_model.
      We select a random batch of (board state, move) pairs from the buffer, and
      we calculate the value of each move as follows:
      1. If the move ends the game, then the value is +1 if the move results
         in a win for the current player, -1 if the move results in a loss 
         (which can only happen if the move is illegal), and 0 if the move 
         fills the board without winning and so results in a draw.
      2. Otherwise, we apply the move to the board state and apply 
         self.target_model to the resulting board state to get values 
         for the possible moves by the opponent at the next stage.  The 
         maximum of those values is the value of the move for the opponent, and
         the negative of that is the value of the move for the current player.
      We then use self.training_model.train_on_batch() to update the weights 
      of self.base_model (and hence also of self.training_model) so that 
      it predicts values for these (state, move) pairs that are closer to the 
      values we have just calculated.
    - After every 100 training steps, we copy the weights from self.base_model to
      self.target_model, so that the next training step will use the updated
      weights for self.base_model.  (This number 100 is self.target_interval.)
    """
    def __init__(self, model=None, sizes=None):
        self.capacity = 10000
        self.batch_size = 128
        self.target_interval = 100
        self.sizes = sizes
        self.create_models(model, sizes)
        self.create_buffer()

    def create_models(self, model=None, sizes=None):
        if sizes is None:
            sizes = (64, 64)
        if model is None: 
            self.base_model = OXVModel(sizes=sizes)
        else:
            self.base_model = model
        self.target_model = keras.models.clone_model(self.base_model)
        self.target_model.set_weights(self.base_model.get_weights())
        self.action_input = keras.Input(shape=(9,), name="action_input")
        self.value_for_action = keras.layers.Dot(axes=1)([self.base_model.output, self.action_input])
        self.training_model = keras.Model(
            inputs=[self.base_model.input, self.action_input], 
            outputs=self.value_for_action
        )
        learning_rate=1e-3
        self.training_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
            loss=keras.losses.Huber(),
        )

    def create_buffer(self):
        self.size = 0
        self.cursor = 0
        self.num_games = 0
        self.num_updates = 0
        self.states = np.zeros((self.capacity, 9, 2), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int32)
        self.history = []

    def remember(self, state, action):
        self.states[self.cursor] = state
        self.actions[self.cursor] = action
        self.cursor = (self.cursor + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def val(self, states, actions, model=None):
        """
        states : np.ndarray of shape (N, 9, 2)
         This is a batch of board states.
        actions : np.ndarray of shape (N,)
         This is a batch of integers in {0,...,8} representing possible moves.
        model : keras.Model
         This is a keras model that takes in a batch of board states
         and outputs a batch of values in [-1, 1] representing the
         expected outcome of the game from the perspective of the player
         whose turn it is to move.

        Returns : a tuple (next_states, has_finish, val) where

        next_states : np.ndarray of shape (N, 9, 2)
         For each i, this is the board state that results from applying action[i] 
         to states[i], except that if the action is illegal then 
         next_states[i] is zero.

        has_finish : np.ndarray of shape (N,)
         For each i, this is 1 if the game is finished after applying action[i]
         to states[i], and 0 otherwise.

        val : np.ndarray of shape (N,)
         For each i, the usual case is that we apply action[i] to states[i] and 
         then evaluate the resulting board state using model, and multiply by -1.
         However, if the specified action ends the game then the rule is different:
         we return +1 if the action results in a win, -1 if the action results 
         in a loss (including a loss because the action is illegal), and 0 if the 
         action results in a draw.
        """
        stages = states.sum(axis=(-2,-1)).astype(np.int32)
        players = stages % 2
        offsets = OXBoard.eee[actions, players]
        is_legal = ((states.sum(axis=-1) * offsets.sum(axis=-1)).max(axis=-1) == 0) * 1
        next_states = is_legal[:,None,None] * (states + offsets)
        has_wins = ((OXBoard.wins @ next_states).max(axis=-2) >= 3) * 1
        has_win = np.where(players, has_wins[:,1], has_wins[:,0]) * is_legal
        has_loss = (np.where(players, has_wins[:,0], has_wins[:,1]) + (1 - is_legal) >= 1) * 1
        has_draw = (stages >= 8) * (1 - has_win) * (1 - has_loss)
        has_finish = has_win + has_loss + has_draw
        if model is None:
            predictions = np.zeros((len(states),))
        else:
            predictions = model.predict_on_batch(next_states).max(axis=-1)
        vals = has_win - has_loss - (1 - has_finish) * predictions
        return (next_states, has_finish, vals)

    def update(self):
        ids = np.random.randint(self.size, size=self.batch_size)
        states = self.states[ids]
        actions = self.actions[ids]
        next_states, has_finish, vals = self.val(states, actions, self.target_model)
        one_hot = np.eye(9, dtype=np.float32)[actions]
        self.training_model.reset_metrics()
        loss = float(self.training_model.train_on_batch([states, one_hot], vals[:, None]))
        self.num_updates += 1
        if self.num_updates % self.target_interval == 0:
            assert(self.base_model is not None)
            self.target_model.set_weights(self.base_model.get_weights())
        return loss

    def warmup(self, n=1000):
        for _ in range(n):
            state = np.zeros((9, 2), dtype=np.float32)
            for _ in range(9):
                action = np.random.randint(9)
                self.remember(state, action)
                states = np.array([state])
                actions = np.array([action], dtype=np.int32)
                next_states, has_finish, _ = self.val(states, actions, None)
                state = next_states[0]
                if has_finish[0]:
                    break
                
    def play(self, epsilon=0.1):
        state = np.zeros((9, 2), dtype=np.float32)
        for stage in range(9):
            player = ['O','X'][stage % 2]
            opponent = ['O','X'][(1 + stage) % 2]
            if np.random.rand() < epsilon:
                action = np.random.randint(9)
                print(f"{player} plays {action} (random)")
            else:
                vals = self.target_model.predict_on_batch(state[None])[0] # type: ignore
                vals_string = ", ".join(f"{v:.2f}" for v in vals)
                action = int(np.argmax(vals))
                print(f"{player} plays argmax([{vals_string}]) = {action} (greedy)")
            states = np.array([state])
            actions = np.array([action], dtype=np.int32)
            (next_states, has_finish, vals) = self.val(states, actions, self.base_model)
            self.remember(state, action)
            state = next_states[0]
            print(OXBoard(state).ascii(numbers=True))
            if has_finish[0]:
                if vals[0] > 0:
                    print(f"{player} wins")
                elif vals[0] < 0:
                    print(f"{opponent} wins")
                else:
                    print("draw")
                break

    def train(self, games=3000, epsilon_start=0.3, epsilon_end=0.05,
              decay_games=2000, updates_per_game=2, report_every=100):
        if self.size == 0:
            self.warmup()
        if games < 0 or decay_games < 1 or updates_per_game < 1:
            raise ValueError("invalid training budget")
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("require 0 <= epsilon_end <= epsilon_start <= 1")
        outcome_counts = np.zeros(3, dtype=int)  # O loses, draw, O wins
        last_loss = None
        new_history = []
        for local_game in range(games):
            fraction = min(self.num_games / decay_games, 1.0)
            epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)
            state = np.zeros((9, 2), dtype=np.float32)
            for stage in range(9):
                if np.random.rand() < epsilon:
                    action = np.random.randint(9)
                else:
                    assert(self.base_model is not None)
                    vals = self.base_model.predict_on_batch(state[None])[0] # type: ignore
                    action = int(np.argmax(vals))
                states = np.array([state])
                actions = np.array([action], dtype=np.int32)
                (next_states, has_finish, vals) = self.val(states, actions, self.base_model)
                self.remember(state, action)
                if has_finish[0]:
                    k = int(1 + (-1) ** stage * vals[0])
                    outcome_counts[k] += 1
                    break
                state = next_states[0]
            self.num_games += 1
            for _ in range(updates_per_game):
                last_loss = self.update()
            if report_every and (self.num_games % report_every == 0 or local_game == games - 1):
                row = dict(num_games=self.num_games, 
                           epsilon=float(epsilon), 
                           loss=last_loss,
                           o_wins=int(outcome_counts[0]), 
                           draws=int(outcome_counts[1]),
                           x_wins=int(outcome_counts[2]),
                           )
                self.history.append(row)
                print(row, flush=True)
                new_history.append(row)
                outcome_counts[:] = 0
        return new_history

