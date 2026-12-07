"""Convert a supported OpenQASM 3 subset into the existing dqsim transport."""

from ml.circuit import digest


MAX_SOURCE_BYTES = 8 * 1024**2  # Match the existing QASM 2 default until limits are evaluated.
TOKEN_WINDOW = 4096


def parse_statements(text):
    """Build the reference AST without retaining a whole-program ANTLR parse tree."""
    from antlr4.Token import Token
    from antlr4.atn.PredictionMode import PredictionMode
    from openqasm3 import ast
    from openqasm3 import parser as frontend

    lexer = frontend.qasm3Lexer(frontend.InputStream(text))
    lexer.removeErrorListeners()
    lexer.addErrorListener(frontend._RaiseOnErrorListener())
    tokens = frontend.CommonTokenStream(lexer)
    parser = frontend.qasm3Parser(tokens)
    parser.removeErrorListeners()
    parser._errHandler = frontend.BailErrorStrategy()
    parser._interp.predictionMode = PredictionMode.SLL
    version = None
    if tokens.LA(1) == parser.OPENQASM:
        version = parser.version().VersionSpecifier().getText()
        parts = tuple(map(int, version.split('.')))
        if len(parts) > 2 or not frontend.MIN_SUPPORTED_VERSION <= parts <= frontend.MAX_SUPPORTED_VERSION:
            raise frontend.QASM3ParsingError(f"program reports being unsupported version '{version}'")
    statements = []
    visitor = frontend.QASMNodeVisitor()
    # The reference program rule is `version? statementOrScope* EOF`. Keep the
    # same global visitor scope while dropping each statement's concrete tree.
    with visitor._push_context(frontend.qasm3Parser.ProgramContext(parser)):
        while tokens.LA(1) != Token.EOF:
            position = tokens.index
            statements.append(visitor.visit(parser.statementOrScope()))
            if tokens.index <= position:
                raise frontend.QASM3ParsingError('statement parser did not consume input')
            if tokens.index >= TOKEN_WINDOW:
                # No parse rule is active here. Retain the current token and any
                # lookahead already pulled from the lexer, but not the consumed prefix.
                del tokens.tokens[:tokens.index]
                tokens.index = 0
                for index, token in enumerate(tokens.tokens):
                    token.tokenIndex = index
    return ast.Program(statements, version=version)


def parse_program(text, stage):
    from antlr4.error.Errors import ParseCancellationException
    import openqasm3

    try:
        return parse_statements(text), 'statement-sll'
    except ParseCancellationException:
        pass  # Retry with full parser context, never with error recovery.
    stage('parse_reference_fallback')
    return openqasm3.parse(text), 'reference-ll'


def validate_program(program):
    from dqsim import QASMImportError
    from openqasm3 import ast
    from openqasm3.visitor import QASMVisitor

    if not program.version or program.version.split('.', 1)[0] != '3':
        raise QASMImportError('Expected an OPENQASM 3 version declaration')
    allowed = (ast.Include, ast.QubitDeclaration, ast.ClassicalDeclaration, ast.QuantumGateDefinition,
               ast.QuantumGate, ast.QuantumMeasurementStatement, ast.QuantumReset, ast.QuantumBarrier,
               ast.BranchingStatement, ast.AliasStatement)
    includes = []
    qubit_widths = {}
    classical_bits = {}
    aliases = 0
    top_level = {id(node) for node in program.statements}

    def static_alias(node):
        value = node.value
        if isinstance(value, ast.Identifier):
            return value.name in qubit_widths
        if not (isinstance(value, ast.IndexExpression) and isinstance(value.collection, ast.Identifier)
                and len(value.index) == 1 and isinstance(value.index[0], ast.RangeDefinition)):
            return False
        width = qubit_widths.get(value.collection.name)
        bounds = value.index[0]
        return (width is not None and bounds.step is None and isinstance(bounds.start, ast.IntegerLiteral)
                and isinstance(bounds.end, ast.IntegerLiteral) and 0 <= bounds.start.value <= bounds.end.value < width)

    def normalize_condition(node):
        # Dataset exporters use integer 0/1 for single bits; Qiskit expects bool.
        # Leave whole bit-array comparisons and all other expressions untouched.
        condition = node.condition
        if not (isinstance(condition, ast.BinaryExpression) and condition.op is ast.BinaryOperator['==']):
            return
        lhs, rhs = condition.lhs, condition.rhs
        if not isinstance(rhs, ast.IntegerLiteral) or rhs.value not in (0, 1):
            return
        scalar = isinstance(lhs, ast.Identifier) and classical_bits.get(lhs.name) == 'scalar'
        indexed = (isinstance(lhs, ast.IndexExpression) and isinstance(lhs.collection, ast.Identifier)
                   and classical_bits.get(lhs.collection.name) == 'array' and len(lhs.index) == 1
                   and isinstance(lhs.index[0], ast.IntegerLiteral))
        if scalar or indexed:
            condition.rhs = ast.BooleanLiteral(bool(rhs.value))
            condition.rhs.span = rhs.span

    class Validate(QASMVisitor):
        def visit(self, node):
            nonlocal aliases
            reason = None
            if isinstance(node, ast.Pragma):
                reason = 'pragmas are not supported'
            elif isinstance(node, ast.Statement):
                if not isinstance(node, allowed):
                    reason = f'{type(node).__name__} is not supported'
                elif node.annotations:
                    reason = 'annotations are not supported'
                elif isinstance(node, ast.Include):
                    if node.filename != 'stdgates.inc':
                        reason = f'include {node.filename!r} is not supported (only stdgates.inc)'
                    else:
                        includes.append(node.filename)
                elif isinstance(node, ast.QubitDeclaration):
                    if id(node) in top_level and isinstance(node.size, ast.IntegerLiteral):
                        qubit_widths[node.qubit.name] = node.size.value
                elif isinstance(node, ast.AliasStatement):
                    if id(node) not in top_level or not static_alias(node):
                        reason = 'only top-level aliases of a previously declared qubit array or a literal ascending slice are supported'
                    else:
                        aliases += 1
                elif isinstance(node, ast.ClassicalDeclaration):
                    if not isinstance(node.type, ast.BitType):
                        reason = 'only classical bit declarations are supported'
                    elif node.init_expression is not None and not isinstance(node.init_expression,
                                                                            ast.QuantumMeasurement):
                        reason = 'classical initialization requires a measurement'
                    elif id(node) in top_level:
                        classical_bits[node.identifier.name] = 'scalar' if node.type.size is None else 'array'
                elif isinstance(node, ast.BranchingStatement):
                    if node.else_block:
                        reason = 'else branches are not supported'
                    else:
                        normalize_condition(node)
            elif isinstance(node, ast.Identifier) and node.name.startswith('$'):
                reason = 'physical qubit addresses are not supported'
            if reason:
                location = f' at line {node.span.start_line}' if node.span else ''
                raise QASMImportError(f'Unsupported OpenQASM 3 construct{location}: {reason}')
            return super().visit(node)

    Validate().visit(program)
    return includes, aliases


def remove_alias_registers(circuit, aliases):
    """Drop redundant register views, leaving Qiskit's resolved bit operands intact."""
    if not aliases:
        return
    from dqsim import QASMImportError

    covered, registers = set(), []
    for register in circuit.qregs:
        bits = set(register)
        if bits and bits <= covered:
            continue
        registers.append(register)
        covered.update(bits)
    if len(circuit.qregs) - len(registers) != aliases:
        raise QASMImportError('Static aliases did not resolve to redundant quantum register views')
    circuit.qregs = registers


def register_scalar_bits(circuit):
    """Give unregistered scalar bits a singleton register without moving the bits."""
    from qiskit.circuit import ClassicalRegister, QuantumRegister

    names = {reg.name for reg in (*circuit.qregs, *circuit.cregs)}
    for bits, registers, register_type, prefix in (
        (circuit.qubits, circuit.qregs, QuantumRegister, 'q'),
        (circuit.clbits, circuit.cregs, ClassicalRegister, 'c'),
    ):
        covered = {bit for reg in registers for bit in reg}
        for index, bit in enumerate(bits):
            if bit in covered:
                continue
            name = f'dqsim_{prefix}_{index}'
            while name in names:
                name += '_'
            names.add(name)
            circuit.add_register(register_type(name=name, bits=[bit]))


def load_qasm3(path, *, on_stage=None):
    """Load OpenQASM 3, optionally notifying a caller at each stage boundary."""
    from dqsim import QASMImportError, from_qiskit

    def stage(name):
        if on_stage is not None:
            on_stage(name)

    stage('dependency_setup')
    try:
        import openqasm3
        from openqasm3.parser import QASM3ParsingError
        import qiskit_qasm3_import
        from qiskit.exceptions import QiskitError
    except ImportError as exc:
        raise QASMImportError('OpenQASM 3 import requires the optional dependency: install "dqsim[qasm3]"') from exc

    stage('read')
    with path.open('rb') as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise QASMImportError(f'Source/includes exceed {MAX_SOURCE_BYTES} bytes')
    try:
        stage('parse')
        program, parser_mode = parse_program(raw.decode('utf-8-sig'), stage)
    except (QASM3ParsingError, UnicodeError, ValueError, RecursionError) as exc:
        raise QASMImportError(f'OpenQASM 3 parse error: {exc}') from exc
    try:
        stage('validate')
        includes, aliases = validate_program(program)
        stage('convert')
        parsed = qiskit_qasm3_import.convert(program)
        version = program.version
        del program
        stage('normalize_registers')
        remove_alias_registers(parsed, aliases)
        register_scalar_bits(parsed)
        stage('lower')
        imported = from_qiskit(parsed)
    except QASMImportError:
        raise
    except (qiskit_qasm3_import.ConversionError, QiskitError, ValueError, TypeError,
            ArithmeticError, RecursionError) as exc:
        raise QASMImportError(f'OpenQASM 3 conversion error: {exc}') from exc

    stage('provenance')
    provider = f'qiskit-qasm3-import/{qiskit_qasm3_import.__version__}'
    imported.metadata.update(source=str(path), source_sha256=digest(raw), qasm_version=version,
                             parser=f'openqasm3/{openqasm3.__version__}', parser_mode=parser_mode, converter=provider,
                             includes=[{'name': name, 'provider': provider} for name in includes])
    stage('complete')
    return imported
