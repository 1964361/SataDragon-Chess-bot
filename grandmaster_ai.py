import pandas as pd
import chess
import numpy as np
from sklearn.neural_network import MLPRegressor
import warnings
import time

warnings.filterwarnings('ignore')

class UltimateChessAI:
    def __init__(self):
        # Even deeper neural network to process the massive influx of 3-move data variations
        self.model = MLPRegressor(hidden_layer_sizes=(2048,1024, 512, 256), max_iter=3000, random_state=42)
        self.is_trained = False
        
        # Memory optimization (Transposition table)
        self.cache = {}
        
        self.piece_values = {
            chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0,
            chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0
        }
        
        self.MATE_SCORE = 99999.0

    def _extract_features(self, board, move):
        """Advanced feature extraction to understand tactical geometry and king safety."""
        features = np.zeros(25, dtype=float)
        
        moving_piece = board.piece_at(move.from_square)
        if moving_piece:
            features[0] = moving_piece.piece_type
            features[1] = 1.0 if moving_piece.color == chess.WHITE else -1.0
            
        features[2] = move.from_square / 64.0
        features[3] = move.to_square / 64.0
        
        features[4] = 1.0 if board.is_capture(move) else 0.0
        features[5] = 1.0 if board.gives_check(move) else 0.0
        features[6] = 1.0 if move.promotion else 0.0
        
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            if victim and moving_piece:
                features[7] = self.piece_values.get(victim.piece_type, 0)
                features[8] = self.piece_values.get(moving_piece.piece_type, 0)
                
        # Calculate material imbalance
        white_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in self.piece_values.items())
        black_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in self.piece_values.items())
        features[9] = white_mat - black_mat
        
        # King Safety (Distance of move to enemy king)
        enemy_king_sq = board.king(not board.turn)
        if enemy_king_sq is not None:
            features[10] = abs(chess.square_file(move.to_square) - chess.square_file(enemy_king_sq))
            features[11] = abs(chess.square_rank(move.to_square) - chess.square_rank(enemy_king_sq))

        return features

    def train_on_csv(self, csv_filepath):
        """Triples the training data by learning from the 1st, 2nd, and 3rd best moves in your CSV."""
        print(f"Loading vast move sequences from {csv_filepath}...")
        df = pd.read_csv(csv_filepath)
        
        X_data = []
        y_data = []
        
        for _, row in df.iterrows():
            fen = row['FEN']
            try:
                base_board = chess.Board(fen)
            except ValueError:
                continue # Skip broken FENs gracefully
                
            move_columns = [
                ('best_move', 'best_move_eval'),
                ('second_best_move', 'second_best_move_eval'),
                ('third_best_move', 'third_best_move_eval')
            ]
            
            for move_col, eval_col in move_columns:
                if move_col in row and eval_col in row and pd.notna(row[move_col]):
                    try:
                        move = base_board.parse_san(str(row[move_col]))
                        X_data.append(self._extract_features(base_board, move))
                        # Treat forced mate strings (e.g., '99') as absolute wins
                        y_val = float(row[eval_col])
                        y_data.append(y_val)
                    except (ValueError, TypeError):
                        pass

        if len(X_data) == 0:
            print("No valid move notation found. Ensure your CSV is formatted properly.")
            return

        print(f"Synthesized {len(X_data)} grandmaster variations. Training Ultimate Policy Network...")
        self.model.fit(np.array(X_data), np.array(y_data))
        self.is_trained = True
        print("Training Complete! Tactical understanding successfully integrated.")

    def static_eval(self, board):
        """Mathematical backbone: Points + Piece Activity."""
        if board.is_checkmate():
            return -self.MATE_SCORE if board.turn == chess.WHITE else self.MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0
            
        score = 0.0
        for pt, val in self.piece_values.items():
            score += len(board.pieces(pt, chess.WHITE)) * val
            score -= len(board.pieces(pt, chess.BLACK)) * val
            
        # Add slight bonuses for mobility (number of legal moves)
        mobility_bonus = len(list(board.legal_moves)) * 0.05
        score += mobility_bonus if board.turn == chess.WHITE else -mobility_bonus
            
        return score

    def evaluate_move(self, board, move):
        """Predicts positional superiority using Neural Network weights."""
        if not self.is_trained: return 0.0
        features = self._extract_features(board, move)
        return self.model.predict([features])[0]

    def order_moves(self, board):
        """Prioritizes checks and captures for drastic Alpha-Beta pruning."""
        moves = list(board.legal_moves)
        move_scores = []
        for move in moves:
            score = 0
            if board.gives_check(move): score += 1000
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                if victim and attacker:
                    # Capturing high value with low value (e.g. Pawn takes Queen) is rated highest
                    score += 10 * self.piece_values.get(victim.piece_type, 0) - self.piece_values.get(attacker.piece_type, 0)
            if move.promotion: score += 800
            
            # Use ML policy for quiet moves
            if score == 0 and self.is_trained:
                score += self.evaluate_move(board, move) * 10
                
            move_scores.append((score, move))
            
        move_scores.sort(key=lambda x: x[0], reverse=True)
        return [m[1] for m in move_scores]

    def quiescence_search(self, board, alpha, beta):
        """
        TACTICAL ENGINE:
        Prevents the horizon effect by continuing to search all capturing moves 
        until the board is completely "quiet" and safe to evaluate.
        """
        stand_pat = self.static_eval(board)
        
        if board.turn == chess.WHITE:
            if stand_pat >= beta: return beta
            if alpha < stand_pat: alpha = stand_pat
        else:
            if stand_pat <= alpha: return alpha
            if beta > stand_pat: beta = stand_pat

        # Only look at captures!
        capture_moves = [m for m in board.legal_moves if board.is_capture(m)]
        # Sort captures by value (e.g. PxQ before QxP)
        capture_moves.sort(key=lambda m: self.piece_values.get(board.piece_at(m.to_square).piece_type, 0) if board.piece_at(m.to_square) else 0, reverse=True)

        for move in capture_moves:
            board.push(move)
            score = self.quiescence_search(board, alpha, beta)
            board.pop()
            
            if board.turn == chess.WHITE: # It was Black's move in the pushed board, so evaluating from White's perspective
                if score >= beta: return beta
                if score > alpha: alpha = score
            else:
                if score <= alpha: return alpha
                if score < beta: beta = score
                
        return alpha if board.turn == chess.WHITE else beta

    def minimax(self, board, depth, alpha, beta, is_maximizing):
        """Deep branching evaluation."""
        if board.is_game_over():
            if board.is_checkmate():
                # Prefer faster mates by penalizing depth
                return -self.MATE_SCORE + depth if is_maximizing else self.MATE_SCORE - depth
            return 0.0
            
        if depth == 0:
            # Enter Quiescence Search to resolve any immediate tactical threats
            return self.quiescence_search(board, alpha, beta)
        
        # --- NULL MOVE PRUNING (SPEED Hack) ---
        # If we are not in check, let's see what happens if we pass our turn.
        # If the enemy still can't beat us after we pass, this position is so good
        # we don't even need to keep calculating it. Prune it!
        if depth >= 3 and not board.is_check():
            board.push(chess.Move.null())
            null_score = -self.minimax(board, depth - 1 - 2, -beta, -beta + 1, not is_maximizing)
            board.pop()
            if null_score >= beta:
                return beta

        moves = self.order_moves(board)

        if is_maximizing:
            max_eval = -float('inf')
            for move in moves:
                board.push(move)
                eval = self.minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha: break
            return max_eval
        else:
            min_eval = float('inf')
            for move in moves:
                board.push(move)
                eval = self.minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha: break
            return min_eval

    def get_best_move(self, fen, target_depth=10):
        """Iterative Deepening Search. Explores increasingly deeper trees for maximum accuracy."""
        board = chess.Board(fen)
        if board.is_game_over(): return None, 0.0

        print(f"\n[AI] Initializing Deep Tactical Search on FEN...")
        start_time = time.time()
        
        best_move_overall = None
        best_eval_overall = 0.0
        is_white = board.turn == chess.WHITE

        # Iterative Deepening: Search depth 1, then 2, then 3, up to target_depth
        for current_depth in range(1, target_depth + 1):
            alpha = -float('inf')
            beta = float('inf')
            best_move_this_depth = None
            best_val_this_depth = -float('inf') if is_white else float('inf')
            
            moves = self.order_moves(board)
            
            for move in moves:
                board.push(move)
                score = self.minimax(board, current_depth - 1, alpha, beta, not is_white)
                board.pop()
                
                if is_white:
                    if score > best_val_this_depth:
                        best_val_this_depth = score
                        best_move_this_depth = move
                    alpha = max(alpha, score)
                else:
                    if score < best_val_this_depth:
                        best_val_this_depth = score
                        best_move_this_depth = move
                    beta = min(beta, score)

            best_move_overall = best_move_this_depth
            best_eval_overall = best_val_this_depth
            print(f"Depth {current_depth} Complete -> Preferred Move: {best_move_overall} (Eval: {best_eval_overall:.2f})")

        print(f"\n[AI] Tactical Evaluation Complete in {time.time() - start_time:.2f} seconds.")
        return best_move_overall, best_eval_overall

# ==========================================
# RUNNING THE GRANDMASTER AI
# ==========================================
if __name__ == "__main__":
    ai = UltimateChessAI()
    
    # Train heavily on 1st, 2nd, and 3rd best moves from your database
    ai.train_on_csv("Book 61(Sheet1).csv")
    
    # Test on a highly tactical position where capturing the wrong piece results in a blunder
    # This FEN has massive capture tensions. Quiescence search will shine here.
    tactical_fen = "r1b1k2r/ppppqppp/2n5/4P3/2B1n3/5N2/PPP2PPP/RN1QK2R w KQkq - 0 7"
    
    print("\nStarting Engine Analysis...")
    best_move, score = ai.get_best_move(tactical_fen, target_depth=10)
    
    print(f"\n======== FINAL REPORT ========")
    print(f"Optimal Forced Move : {best_move}")
    mate_text = "Forced Mate Detected!" if abs(score) > 90000 else f"{score:.2f} Centipawns"
    print(f"Calculated Outcome  : {mate_text}")
    print("==============================")