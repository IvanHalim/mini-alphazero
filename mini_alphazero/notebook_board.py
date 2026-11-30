"""The same small widget class is printed inline in the learning notebook."""
import numpy as np
from .agents import MCTS
from .models import NeuralEvaluator


class NotebookBoard:
    """A live Jupyter game: buttons are the view; State remains the source of truth."""
    def __init__(self, game, model, simulations=48, human=1):
        import ipywidgets as widgets
        from IPython.display import display
        if human not in (-1,1):
            raise ValueError("human must be 1 or -1")
        self.game,self.model,self.human=game,model,human
        self.search=MCTS(game,NeuralEvaluator(game,model),simulations,seed=123)
        self.state=game.initial_state()
        self.last_result=None
        self.status=widgets.HTML()
        self.cells=[]
        for action in range(game.size*game.size):
            button=widgets.Button(layout=widgets.Layout(width='44px',height='44px'))
            button.on_click(lambda _,a=action:self.move(a))
            self.cells.append(button)
        grid=widgets.GridBox(self.cells,layout=widgets.Layout(
            grid_template_columns=f'repeat({game.size},44px)',grid_gap='4px'))
        self.pass_button=widgets.Button(description='Pass')
        self.pass_button.on_click(lambda _:self.move(game.size*game.size))
        reset=widgets.Button(description='New game',button_style='info')
        reset.on_click(lambda _:self.reset())
        hint=widgets.Button(description='Inspect turn')
        hint.on_click(lambda _:self.inspect())
        self.details=widgets.HTML()
        self.widget=widgets.VBox([self.status,grid,widgets.HBox([reset,hint,self.pass_button]),self.details])
        self.computer_turn()
        self.render()

    def computer_turn(self):
        if self.game.terminal_value(self.state) is None and self.state.to_play!=self.human:
            self.last_result=self.search.search(self.state)
            self.show_statistics(self.last_result,self.state.to_play)
            self.state=self.game.next_state(self.state,int(np.argmax(self.last_result.policy)))

    def move(self, action):
        if self.state.to_play!=self.human or action not in self.game.legal_actions(self.state):
            return
        self.state=self.game.next_state(self.state,action)
        self.computer_turn()
        self.render()

    def reset(self):
        self.state=self.game.initial_state()
        self.details.value=''
        self.computer_turn()
        self.render()

    def inspect(self):
        if self.game.terminal_value(self.state) is None:
            self.last_result=self.search.search(self.state)
            self.show_statistics(self.last_result,self.state.to_play)

    def show_statistics(self, result, player):
        legal=[a for a,p in enumerate(result.priors) if p>0]
        rows=''.join(f'<tr><td>{a}</td><td>{result.priors[a]:.3f}</td>'
                     f'<td>{result.visits[a]}</td><td>{result.q_values[a]:+.3f}</td></tr>'
                     for a in sorted(legal,key=lambda a:-result.visits[a])[:8])
        self.details.value=(f'<p>Analyzed player {player:+d}: network value {result.leaf_value:+.3f}.</p>'
                            '<table><tr><th>Action</th><th>Prior</th><th>Visits</th><th>Q</th></tr>'
                            +rows+'</table>')

    def render(self):
        legal=self.game.legal_actions(self.state)
        value=self.game.terminal_value(self.state)
        symbols={0:'',1:'X',-1:'O'} if self.game.name=='tictactoe' else {0:'',1:'●',-1:'○'}
        for a,button in enumerate(self.cells):
            button.description=symbols[self.state.board[a]]
            button.disabled=a not in legal or self.state.to_play!=self.human
            button.tooltip=f'Row {a//self.game.size+1}, column {a%self.game.size+1}; action {a}'
            button.button_style='success' if a in legal else ''
        self.pass_button.disabled=self.game.size*self.game.size not in legal
        if value is None:
            text='Your turn' if self.state.to_play==self.human else 'Computer turn'
        else:
            winner=value*self.state.to_play
            text='Draw' if not winner else 'You won' if winner==self.human else 'Computer won'
        self.status.value=f'<b>{text}</b>'
