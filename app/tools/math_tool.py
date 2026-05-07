import sympy
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)
from app.state import AgentState


TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def safe_math_eval(expression: str) -> str:
    """
    Safely evaluate a mathematical expression using sympy.
    Supports arithmetic, algebra, equations, percentages, roots, powers.
    Does NOT use eval().
    """
    expr = expression.strip()

    # Handle equation solving: "solve x^2 - 4 = 0" or "x^2 - 4 = 0"
    if "solve" in expr.lower() or "=" in expr:
        return solve_equation(expr)

    # Replace ^ with ** for sympy compatibility
    expr = expr.replace("^", "**")

    # Handle percentage shorthand like "25% of 480"
    if "%" in expr and "of" in expr.lower():
        return solve_percentage(expr)

    # Replace % with /100 for plain percentage expressions
    expr = expr.replace("%", "/100")

    # Parse and evaluate
    parsed = parse_expr(expr, transformations=TRANSFORMATIONS)
    result = sympy.simplify(parsed)
    return str(result)


def solve_equation(expression: str) -> str:
    """Solve an equation for the unknown variable."""
    # Strip "solve" keyword if present
    expr = expression.lower().replace("solve", "").strip()

    if "=" in expr:
        left, right = expr.split("=", 1)
    else:
        left = expr
        right = "0"

    left = left.strip().replace("^", "**")
    right = right.strip().replace("^", "**")

    # Find free symbols
    lhs = parse_expr(left, transformations=TRANSFORMATIONS)
    rhs = parse_expr(right, transformations=TRANSFORMATIONS)
    equation = sympy.Eq(lhs, rhs)

    free_syms = list(equation.free_symbols)
    if not free_syms:
        # Both sides are numeric, just check equality
        return str(sympy.simplify(lhs - rhs) == 0)

    variable = free_syms[0]
    solutions = sympy.solve(equation, variable)
    return f"{variable} = {solutions}"


def solve_percentage(expression: str) -> str:
    """Handle '25% of 480' style queries."""
    import re
    match = re.search(r"([\d.]+)\s*%\s*of\s*([\d.]+)", expression, re.IGNORECASE)
    if match:
        percent = float(match.group(1))
        total = float(match.group(2))
        result = (percent / 100) * total
        return str(result)
    return "Could not parse percentage expression."


def math_node(state: AgentState) -> AgentState:
    """LangGraph node: evaluates mathematical expressions safely."""
    query = state["user_query"]
    try:
        result = safe_math_eval(query)
        return {
            **state,
            "tool_output": result,
            "final_answer": f"Math result: {result}",
        }
    except Exception as e:
        error_msg = f"Math error: {str(e)}. Please check your expression."
        return {
            **state,
            "tool_output": error_msg,
            "final_answer": error_msg,
            "error": str(e),
        }
